#!/usr/bin/env python3
"""E013: where remaining error lives after Temperature Scaling (H2 / question 2)."""

from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "src"))

from metrics import ece_binary  # noqa: E402
from xai_utils import (  # noqa: E402
    SEED_BOOTSTRAP_XAI,
    SEED_RESIDUAL_CV,
    dump_json,
    project_roots,
)

FAMILIES = (
    "logistic_regression",
    "random_forest",
    "xgboost",
    "distilbert_matched",
)


def setup_log(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("e013")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(path, mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def clip_p(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def map_source(raw: str) -> str:
    s = str(raw)
    if s in ("Assassin", "SpamAssassin"):
        return "SpamAssassin"
    if s == "Ling":
        return "Ling-Spam"
    return s  # Enron


def tertile_edges(values: np.ndarray) -> tuple[float, float]:
    q1, q2 = np.quantile(values, [1 / 3, 2 / 3])
    return float(q1), float(q2)


def assign_tertile(values: np.ndarray, q1: float, q2: float) -> np.ndarray:
    out = np.empty(len(values), dtype=object)
    out[values <= q1] = "low"
    out[(values > q1) & (values <= q2)] = "mid"
    out[values > q2] = "high"
    return out


def signed_gap_ci(y: np.ndarray, p: np.ndarray, *, n_resamples: int, seed: int) -> dict:
    y = np.asarray(y, dtype=float)
    p = clip_p(p)
    gap = float(p.mean() - y.mean())
    rng = np.random.default_rng(seed)
    n = len(y)
    boots = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(p[idx].mean() - y[idx].mean())
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"signed_gap": gap, "gap_ci_low": float(lo), "gap_ci_high": float(hi)}


def subgroup_metrics(y: np.ndarray, p: np.ndarray, *, seed: int) -> dict:
    y = np.asarray(y)
    p = clip_p(p)
    n = int(len(y))
    out = {
        "n": n,
        "n_pos": int(y.sum()),
        "mean_p_temp": float(p.mean()) if n else np.nan,
        "obs_rate": float(y.mean()) if n else np.nan,
        "brier": float(brier_score_loss(y, p)) if n else np.nan,
        "ece": float(ece_binary(y, p)) if n >= 2 else np.nan,
        "ece_unstable": bool(n < 500),
    }
    if n >= 2:
        out.update(signed_gap_ci(y, p, n_resamples=1000, seed=seed))
    else:
        out.update({"signed_gap": np.nan, "gap_ci_low": np.nan, "gap_ci_high": np.nan})
    return out


def oof_logloss_delta(
    y: np.ndarray,
    z: np.ndarray,
    extra: np.ndarray,
    *,
    seed: int,
) -> dict:
    """Base: y ~ z; extended: y ~ z + extras + interactions with z. Return OOF losses and delta CI."""
    y = np.asarray(y, dtype=int)
    z = np.asarray(z, dtype=float).reshape(-1, 1)
    extra = np.asarray(extra, dtype=float)
    if extra.ndim == 1:
        extra = extra.reshape(-1, 1)

    scaler = StandardScaler()
    extra_s = scaler.fit_transform(extra)

    # interactions with z
    inter = extra_s * z
    x_ext = np.hstack([z, extra_s, inter])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    p_base = np.zeros(len(y), dtype=float)
    p_ext = np.zeros(len(y), dtype=float)

    for train_idx, test_idx in skf.split(z, y):
        # Base
        base = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
        base.fit(z[train_idx], y[train_idx])
        p_base[test_idx] = base.predict_proba(z[test_idx])[:, 1]

        # Extended
        ext = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
        ext.fit(x_ext[train_idx], y[train_idx])
        p_ext[test_idx] = ext.predict_proba(x_ext[test_idx])[:, 1]

    eps = 1e-7
    p_base = np.clip(p_base, eps, 1 - eps)
    p_ext = np.clip(p_ext, eps, 1 - eps)
    loss_base_i = -(y * np.log(p_base) + (1 - y) * np.log(1 - p_base))
    loss_ext_i = -(y * np.log(p_ext) + (1 - y) * np.log(1 - p_ext))
    diff = loss_base_i - loss_ext_i  # positive => extended helps
    delta = float(diff.mean())
    loss_base = float(loss_base_i.mean())
    loss_ext = float(loss_ext_i.mean())

    rng = np.random.default_rng(SEED_BOOTSTRAP_XAI)
    n = len(diff)
    boots = np.empty(1000, dtype=float)
    for i in range(1000):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(diff[idx].mean())
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "loss_base": loss_base,
        "loss_extended": loss_ext,
        "delta": delta,
        "delta_ci_low": float(lo),
        "delta_ci_high": float(hi),
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        # also sklearn log_loss for reference
        "log_loss_base_sklearn": float(log_loss(y, p_base)),
        "log_loss_extended_sklearn": float(log_loss(y, p_ext)),
    }


def save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    roots = project_roots()
    exp_dir = roots["experiments"] / "E013-residual-error-diagnosis"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = setup_log(exp_dir / "run.log")

    dropped_subgroups: list[dict] = []
    subgroup_rows: list[dict] = []
    residual_rows: list[dict] = []
    alerts: list[str] = []

    try:
        test = pd.read_parquet(roots["xai_cache"] / "test_context.parquet")
        val = pd.read_parquet(roots["xai_cache"] / "val_context.parquet")
        test = test.copy()
        val = val.copy()
        test["source3"] = test["source"].map(map_source)
        val["source3"] = val["source"].map(map_source)

        y_test = test["label"].to_numpy()

        for fam in FAMILIES:
            log.info("Family %s", fam)
            p_temp = test[f"{fam}_temperature"].to_numpy()
            u_test = test[f"{fam}_u"].to_numpy()
            s_test = test["s_semantic"].to_numpy()
            n_words_test = test["n_words"].to_numpy().astype(float)

            u_val = val[f"{fam}_u"].to_numpy()
            s_val = val["s_semantic"].to_numpy()
            n_words_val = val["n_words"].to_numpy().astype(float)

            # Validation tertile cut points
            u_q1, u_q2 = tertile_edges(u_val)
            s_q1, s_q2 = tertile_edges(s_val)
            w_q1, w_q2 = tertile_edges(n_words_val)

            assignments = {
                "u_tertile": assign_tertile(u_test, u_q1, u_q2),
                "s_tertile": assign_tertile(s_test, s_q1, s_q2),
                "n_words_tertile": assign_tertile(n_words_test, w_q1, w_q2),
                "source": test["source3"].to_numpy(),
            }
            cut_points = {
                "u_tertile": {"q1": u_q1, "q2": u_q2},
                "s_tertile": {"q1": s_q1, "q2": s_q2},
                "n_words_tertile": {"q1": w_q1, "q2": w_q2},
                "source": {"levels": sorted(test["source3"].unique().tolist())},
            }

            for grouping, labels in assignments.items():
                for level in sorted(set(labels.tolist()), key=str):
                    mask = labels == level
                    n = int(mask.sum())
                    if n < 200:
                        dropped_subgroups.append(
                            {
                                "family": fam,
                                "grouping": grouping,
                                "level": str(level),
                                "n": n,
                                "action": "dropped",
                                "reason": "n < 200",
                            }
                        )
                        log.info("Drop subgroup %s/%s n=%d", grouping, level, n)
                        continue
                    m = subgroup_metrics(y_test[mask], p_temp[mask], seed=SEED_BOOTSTRAP_XAI)
                    subgroup_rows.append(
                        {
                            "family": fam,
                            "grouping": grouping,
                            "level": str(level),
                            **m,
                            "cut_points": json_safe(cut_points[grouping]),
                        }
                    )

            # Residual information tests
            z_temp = logit(clip_p(p_temp))
            extras_us = np.column_stack([u_test, s_test])
            res_us = oof_logloss_delta(y_test, z_temp, extras_us, seed=SEED_RESIDUAL_CV)
            residual_rows.append(
                {
                    "family": fam,
                    "covariates": "u+s+interactions",
                    **res_us,
                    "spearman_u_s": float(spearmanr(u_test, s_test).correlation),
                    "spearman_u_s_pvalue": float(spearmanr(u_test, s_test).pvalue),
                }
            )
            if res_us["ci_excludes_zero"]:
                msg = (
                    f"ALERT {fam}: delta CI excludes 0 for u+s "
                    f"({res_us['delta_ci_low']:.6g}, {res_us['delta_ci_high']:.6g})"
                )
                alerts.append(msg)
                log.warning(msg)

            extras_usw = np.column_stack([u_test, s_test, n_words_test])
            res_usw = oof_logloss_delta(y_test, z_temp, extras_usw, seed=SEED_RESIDUAL_CV)
            residual_rows.append(
                {
                    "family": fam,
                    "covariates": "u+s+n_words+interactions",
                    **res_usw,
                    "spearman_u_s": float(spearmanr(u_test, s_test).correlation),
                    "spearman_u_s_pvalue": float(spearmanr(u_test, s_test).pvalue),
                }
            )
            src = test["source3"].to_numpy()
            src_spam = (src == "SpamAssassin").astype(float)
            src_ling = (src == "Ling-Spam").astype(float)
            extras_uss = np.column_stack([u_test, s_test, src_spam, src_ling])
            res_uss = oof_logloss_delta(y_test, z_temp, extras_uss, seed=SEED_RESIDUAL_CV)
            residual_rows.append(
                {
                    "family": fam,
                    "covariates": "u+s+source+interactions",
                    **res_uss,
                    "spearman_u_s": float(spearmanr(u_test, s_test).correlation),
                    "spearman_u_s_pvalue": float(spearmanr(u_test, s_test).pvalue),
                }
            )
            extras_usws = np.column_stack([u_test, s_test, n_words_test, src_spam, src_ling])
            res_usws = oof_logloss_delta(y_test, z_temp, extras_usws, seed=SEED_RESIDUAL_CV)
            residual_rows.append(
                {
                    "family": fam,
                    "covariates": "u+s+n_words+source+interactions",
                    **res_usws,
                    "spearman_u_s": float(spearmanr(u_test, s_test).correlation),
                    "spearman_u_s_pvalue": float(spearmanr(u_test, s_test).pvalue),
                }
            )
            for label, res in (("u+s+source", res_uss), ("u+s+n_words+source", res_usws)):
                if res["ci_excludes_zero"]:
                    msg = (
                        f"ALERT {fam}: delta CI excludes 0 for {label} "
                        f"({res['delta_ci_low']:.6g}, {res['delta_ci_high']:.6g})"
                    )
                    alerts.append(msg)
                    log.warning(msg)

            if res_usw["ci_excludes_zero"]:
                msg = (
                    f"ALERT {fam}: delta CI excludes 0 for u+s+n_words "
                    f"({res_usw['delta_ci_low']:.6g}, {res_usw['delta_ci_high']:.6g})"
                )
                alerts.append(msg)
                log.warning(msg)

            log.info(
                "%s delta_us=%.6g CI[%.6g, %.6g] excludes0=%s; spearman(u,s)=%.4f",
                fam,
                res_us["delta"],
                res_us["delta_ci_low"],
                res_us["delta_ci_high"],
                res_us["ci_excludes_zero"],
                residual_rows[-2]["spearman_u_s"],
            )

        df_sub = pd.DataFrame(subgroup_rows)
        # stringify cut_points for CSV
        if "cut_points" in df_sub.columns:
            df_sub["cut_points"] = df_sub["cut_points"].astype(str)
        df_sub.to_csv(exp_dir / "table_XAI2_subgroup_gaps.csv", index=False)

        df_res = pd.DataFrame(residual_rows)
        df_res.to_csv(exp_dir / "table_XAI3_residual_information.csv", index=False)
        df_res[df_res["covariates"].str.contains("source")].to_csv(
            exp_dir / "table_XAI3b_residual_source.csv", index=False
        )
        pd.DataFrame(dropped_subgroups).to_csv(exp_dir / "dropped_subgroups.csv", index=False)

        # Fig XAI3: forest plot of signed gaps, one panel per family
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        for ax, fam in zip(axes.ravel(), FAMILIES):
            sub = df_sub[df_sub["family"] == fam].copy()
            sub["label"] = sub["grouping"] + "=" + sub["level"]
            sub = sub.iloc[::-1]  # top-to-bottom readable
            y = np.arange(len(sub))
            ax.errorbar(
                sub["signed_gap"],
                y,
                xerr=[
                    sub["signed_gap"] - sub["gap_ci_low"],
                    sub["gap_ci_high"] - sub["signed_gap"],
                ],
                fmt="o",
                color="#4C78A8",
                ecolor="#9ecae1",
                capsize=2,
                markersize=4,
            )
            ax.axvline(0.0, color="0.5", linestyle="--", linewidth=1)
            ax.set_yticks(y)
            ax.set_yticklabels(sub["label"], fontsize=7)
            ax.set_xlabel("Signed gap (mean p_temp - obs rate)")
            short = {
                "logistic_regression": "LR",
                "random_forest": "RF",
                "xgboost": "XGB",
                "distilbert_matched": "DB",
            }[fam]
            ax.text(0.01, 1.02, short, transform=ax.transAxes, fontsize=10, va="bottom")
        save_fig(fig, exp_dir / "Fig_XAI3_subgroup_gaps.png")

        any_exclude = any(r["ci_excludes_zero"] for r in residual_rows)
        results = {
            "experiment": "E013-residual-error-diagnosis",
            "purpose": "Test whether residual calibration error after TS is predictable from u, s, length, source.",
            "seed_bootstrap": SEED_BOOTSTRAP_XAI,
            "seed_cv": SEED_RESIDUAL_CV,
            "source_mapping": "Assassin+SpamAssassin -> SpamAssassin; Ling -> Ling-Spam; Enron unchanged",
            "dropped_subgroups": dropped_subgroups,
            "alerts": alerts,
            "stop_and_ask_sop": any_exclude,
            "residual_summary": residual_rows,
            "outputs": [
                "table_XAI2_subgroup_gaps.csv",
                "table_XAI3_residual_information.csv",
                "table_XAI3b_residual_source.csv",
                "Fig_XAI3_subgroup_gaps.png",
                "dropped_subgroups.csv",
            ],
        }
        dump_json(exp_dir / "results.json", results)

        interp = (
            "If the CI of delta includes 0 for a family, covariates carry no usable extra "
            "information for that family, which explains why the adaptive calibrator cannot beat TS. "
            "If the CI excludes 0, report to Dr Sop the same day before continuing."
        )
        if any_exclude:
            interp += " ALERT: at least one family/covariate set has delta CI excluding 0 — stop and notify Dr Sop."

        (exp_dir / "EXPERIMENT.md").write_text(
            f"""# E013 residual error diagnosis

## Purpose
Explain the null adaptive-versus-Temperature result by testing whether remaining error after TS still depends on the email (entropy u, semantic ambiguity s, length, source).

## Protocol
- Use archived `p_temp` on the locked 7,993-row test set.
- Subgroup cut points from the validation set: tertiles of u, s, n_words; source mapped to three corpora.
- Subgroups with n < 200 dropped; ECE marked unstable if n < 500.
- Residual test: 5-fold stratified CV (seed 20260916). Base `y ~ z_temp`; extended `y ~ z_temp + standardised covariates + interactions with z_temp`.
- Delta = mean(per-email log-loss_base − log-loss_extended); 95% bootstrap CI over emails (seed 20260915).

## Command
```bash
.venv/bin/python scripts/xai/run_e013_residual_error.py
```

## Seed
Bootstrap 20260915; CV 20260916.

## Outputs
- `table_XAI2_subgroup_gaps.csv`
- `table_XAI3_residual_information.csv`
- `table_XAI3b_residual_source.csv`
- `Fig_XAI3_subgroup_gaps.png`
- `dropped_subgroups.csv`

## Result
See `table_XAI3_residual_information.csv` and `table_XAI3b_residual_source.csv`. stop_and_ask_sop={any_exclude}.

## Interpretation
{interp}

## Limitations
Source labels Assassin and SpamAssassin are merged for the three-corpus analysis. Subgroup ECE is unstable for n < 500.
""",
            encoding="utf-8",
        )
        log.info("E013 complete; stop_and_ask_sop=%s", any_exclude)
        return 0
    except Exception as exc:
        log.error("E013 failed: %s\n%s", exc, traceback.format_exc())
        dump_json(
            exp_dir / "results.json",
            {"experiment": "E013-residual-error-diagnosis", "status": "FAIL", "error": str(exc)},
        )
        return 1


def json_safe(obj):
    return obj


if __name__ == "__main__":
    raise SystemExit(main())
