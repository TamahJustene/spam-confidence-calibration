#!/usr/bin/env python3
"""E012: direction and shape of miscalibration (uncalibrated vs Temperature Scaling)."""

from __future__ import annotations

import json
import logging
import sys
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "src"))

from metrics import ece_binary  # noqa: E402
from xai_utils import SEED_BOOTSTRAP_XAI, dump_json, project_roots  # noqa: E402

FAMILIES = (
    ("logistic_regression", "LR"),
    ("random_forest", "RF"),
    ("xgboost", "XGB"),
    ("distilbert_matched", "DB"),
)

# Locked Table 2 (manuscript) — acceptance to 4 decimals
LOCKED_ECE = {
    "logistic_regression": {"uncal": 0.0567, "temp": 0.0080},
    "random_forest": {"uncal": 0.0896, "temp": 0.0056},
    "xgboost": {"uncal": 0.0279, "temp": 0.0068},
    "distilbert_matched": {"uncal": 0.0070, "temp": 0.0038},
}

STORED_T = {
    "logistic_regression": 0.4110372246530321,
    "random_forest": 0.2653662092995765,
    "xgboost": 0.5794624889707556,
    "distilbert_matched": 1.525844905713439,
}


def setup_log(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("e012")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(path, mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def clip_p(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def reliability_table(y: np.ndarray, p: np.ndarray, *, n_bins: int, mode: str) -> list[dict]:
    y = np.asarray(y, dtype=float)
    p = clip_p(p)
    if mode == "equal_width":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        bin_ids = np.digitize(p, edges[1:-1], right=False)
    elif mode == "equal_mass":
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(p, quantiles))
        if len(edges) < 2:
            edges = np.array([0.0, 1.0])
        bin_ids = np.digitize(p, edges[1:-1], right=False)
        n_bins = len(edges) - 1
    else:
        raise ValueError(mode)

    rows = []
    for b in range(n_bins):
        m = bin_ids == b
        n = int(m.sum())
        if n == 0:
            rows.append(
                {
                    "bin": b,
                    "n": 0,
                    "mean_pred": np.nan,
                    "obs_rate": np.nan,
                    "signed_gap": np.nan,
                }
            )
            continue
        mean_pred = float(p[m].mean())
        obs = float(y[m].mean())
        rows.append(
            {
                "bin": b,
                "n": n,
                "mean_pred": mean_pred,
                "obs_rate": obs,
                "signed_gap": mean_pred - obs,
            }
        )
    return rows


def predicted_confidence(p: np.ndarray) -> np.ndarray:
    p = clip_p(p)
    return np.maximum(p, 1.0 - p)


def correct_mask(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pred = (p >= 0.5).astype(int)
    return pred == np.asarray(y, dtype=int)


def oci_with_ci(y: np.ndarray, p: np.ndarray, *, n_resamples: int, seed: int) -> dict:
    y = np.asarray(y)
    p = clip_p(p)
    conf = predicted_confidence(p)
    acc = correct_mask(y, p).astype(float)
    point = float(conf.mean() - acc.mean())
    rng = np.random.default_rng(seed)
    n = len(y)
    boots = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(conf[idx].mean() - acc[idx].mean())
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "oci": point,
        "oci_ci_low": float(lo),
        "oci_ci_high": float(hi),
        "mean_conf": float(conf.mean()),
        "mean_acc": float(acc.mean()),
        "n_resamples": n_resamples,
        "seed": seed,
    }


def fit_ab_recalibration(y_val: np.ndarray, p_val: np.ndarray) -> tuple[float, float, LogisticRegression]:
    z = logit(clip_p(p_val)).reshape(-1, 1)
    clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    clf.fit(z, np.asarray(y_val, dtype=int))
    a = float(clf.coef_.ravel()[0])
    b = float(clf.intercept_.ravel()[0])
    return a, b, clf


def apply_ab(clf: LogisticRegression, p: np.ndarray) -> np.ndarray:
    z = logit(clip_p(p)).reshape(-1, 1)
    return clf.predict_proba(z)[:, 1]


def save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    roots = project_roots()
    exp_dir = roots["experiments"] / "E012-miscalibration-shape"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = setup_log(exp_dir / "run.log")

    try:
        test = pd.read_parquet(roots["xai_cache"] / "test_context.parquet")
        val = pd.read_parquet(roots["xai_cache"] / "val_context.parquet")
        y_test = test["label"].to_numpy()
        y_val = val["label"].to_numpy()

        reliability_rows = []
        summary_rows = []
        hist_data = {}
        reliab_plot = {}

        for fam, short in FAMILIES:
            log.info("Processing %s", fam)
            p_uncal = test[f"{fam}_uncalibrated"].to_numpy()
            p_temp = test[f"{fam}_temperature"].to_numpy()
            p_val_uncal = val[f"{fam}_uncalibrated"].to_numpy()

            ece_uncal = ece_binary(y_test, p_uncal)
            ece_temp = ece_binary(y_test, p_temp)

            locked = LOCKED_ECE[fam]
            ok_uncal = abs(ece_uncal - locked["uncal"]) < 5e-5  # 4-decimal match
            ok_temp = abs(ece_temp - locked["temp"]) < 5e-5
            # Round-to-4-decimals equality (acceptance wording)
            ok_uncal = round(ece_uncal, 4) == round(locked["uncal"], 4)
            ok_temp = round(ece_temp, 4) == round(locked["temp"], 4)
            if not (ok_uncal and ok_temp):
                raise AssertionError(
                    f"ECE mismatch for {fam}: uncal {ece_uncal:.6f} vs {locked['uncal']}, "
                    f"temp {ece_temp:.6f} vs {locked['temp']}"
                )

            for state, p in (("uncalibrated", p_uncal), ("temperature", p_temp)):
                for mode in ("equal_width", "equal_mass"):
                    for row in reliability_table(y_test, p, n_bins=15, mode=mode):
                        reliability_rows.append(
                            {"family": fam, "state": state, "binning": mode, **row}
                        )
                reliab_plot[(fam, state)] = reliability_table(
                    y_test, p, n_bins=15, mode="equal_width"
                )

            oci_uncal = oci_with_ci(y_test, p_uncal, n_resamples=1000, seed=SEED_BOOTSTRAP_XAI)
            oci_temp = oci_with_ci(y_test, p_temp, n_resamples=1000, seed=SEED_BOOTSTRAP_XAI)

            a, b, clf = fit_ab_recalibration(y_val, p_val_uncal)
            p_ab = apply_ab(clf, p_uncal)
            ece_ab = ece_binary(y_test, p_ab)

            removed_ts = float(ece_uncal - ece_temp)
            removed_ab = float(ece_uncal - ece_ab)
            frac_ts = float(removed_ts / ece_uncal) if ece_uncal > 0 else np.nan
            frac_ab = float(removed_ab / ece_uncal) if ece_uncal > 0 else np.nan

            T = STORED_T[fam]
            summary_rows.append(
                {
                    "family": fam,
                    "T": T,
                    "a": a,
                    "b": b,
                    "OCI_uncal": oci_uncal["oci"],
                    "OCI_ci_low": oci_uncal["oci_ci_low"],
                    "OCI_ci_high": oci_uncal["oci_ci_high"],
                    "OCI_temp": oci_temp["oci"],
                    "OCI_temp_ci_low": oci_temp["oci_ci_low"],
                    "OCI_temp_ci_high": oci_temp["oci_ci_high"],
                    "ECE_uncal": ece_uncal,
                    "ECE_temp": ece_temp,
                    "ECE_after_ab_fit": ece_ab,
                    "ECE_removed_by_TS": removed_ts,
                    "ECE_removed_by_ab": removed_ab,
                    "frac_ECE_removed_by_TS": frac_ts,
                    "frac_ECE_removed_by_ab": frac_ab,
                    "reading_a": (
                        "overconfident_logits" if a < 1 else "underconfident_logits" if a > 1 else "unit_slope"
                    ),
                }
            )
            hist_data[fam] = {
                "uncal": predicted_confidence(p_uncal),
                "temp": predicted_confidence(p_temp),
            }
            log.info(
                "%s ECE_uncal=%.4f ECE_temp=%.4f ECE_ab=%.4f a=%.4f b=%.4f OCI_uncal=%.4f",
                short,
                ece_uncal,
                ece_temp,
                ece_ab,
                a,
                b,
                oci_uncal["oci"],
            )

        # Tables
        table1 = pd.DataFrame(summary_rows)
        table1_out = table1[
            [
                "family",
                "T",
                "a",
                "b",
                "OCI_uncal",
                "OCI_ci_low",
                "OCI_ci_high",
                "OCI_temp",
                "ECE_uncal",
                "ECE_temp",
                "ECE_after_ab_fit",
            ]
        ]
        table1_out.to_csv(exp_dir / "table_XAI1_miscalibration_direction.csv", index=False)
        pd.DataFrame(reliability_rows).to_csv(exp_dir / "table_XAI1_reliability_bins.csv", index=False)

        # Fig XAI1: 2x2 reliability diagrams, uncal + TS overlaid
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 8.0))
        for ax, (fam, short) in zip(axes.ravel(), FAMILIES):
            for state, marker, color in (
                ("uncalibrated", "o", "#4C78A8"),
                ("temperature", "s", "#F58518"),
            ):
                rows = reliab_plot[(fam, state)]
                xs = [r["mean_pred"] for r in rows if r["n"] > 0]
                ys = [r["obs_rate"] for r in rows if r["n"] > 0]
                ax.plot(xs, ys, marker=marker, linestyle="-", color=color, label=state, markersize=4)
            ax.plot([0, 1], [0, 1], color="0.5", linestyle="--", linewidth=1)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xlabel("Mean predicted probability")
            ax.set_ylabel("Observed positive rate")
            ax.text(0.03, 0.97, short, transform=ax.transAxes, va="top", fontsize=10)
            ax.legend(frameon=False, fontsize=8, loc="lower right")
        save_fig(fig, exp_dir / "Fig_XAI1_reliability_diagrams.png")

        # Fig XAI2: confidence histograms (20 bins), uncal vs TS
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 8.0))
        bins = np.linspace(0.5, 1.0, 21)
        for ax, (fam, short) in zip(axes.ravel(), FAMILIES):
            ax.hist(
                hist_data[fam]["uncal"],
                bins=bins,
                alpha=0.55,
                color="#4C78A8",
                label="uncalibrated",
                density=True,
            )
            ax.hist(
                hist_data[fam]["temp"],
                bins=bins,
                alpha=0.55,
                color="#F58518",
                label="temperature",
                density=True,
                histtype="step",
                linewidth=1.5,
            )
            ax.set_xlabel("Predicted-class confidence")
            ax.set_ylabel("Density")
            ax.text(0.03, 0.97, short, transform=ax.transAxes, va="top", fontsize=10)
            ax.legend(frameon=False, fontsize=8)
        save_fig(fig, exp_dir / "Fig_XAI2_confidence_histograms.png")

        results = {
            "experiment": "E012-miscalibration-shape",
            "purpose": "Direction and shape of miscalibration; global scale/shift vs residual structure.",
            "seed_bootstrap": SEED_BOOTSTRAP_XAI,
            "acceptance_ece_4dp": {
                fam: {
                    "ECE_uncal": float(table1.loc[table1.family == fam, "ECE_uncal"].iloc[0]),
                    "ECE_temp": float(table1.loc[table1.family == fam, "ECE_temp"].iloc[0]),
                    "locked_uncal": LOCKED_ECE[fam]["uncal"],
                    "locked_temp": LOCKED_ECE[fam]["temp"],
                    "pass": True,
                }
                for fam, _ in FAMILIES
            },
            "summary": summary_rows,
            "outputs": [
                "table_XAI1_miscalibration_direction.csv",
                "table_XAI1_reliability_bins.csv",
                "Fig_XAI1_reliability_diagrams.png",
                "Fig_XAI2_confidence_histograms.png",
            ],
        }
        dump_json(exp_dir / "results.json", results)

        (exp_dir / "EXPERIMENT.md").write_text(
            """# E012 miscalibration shape

## Purpose
Measure whether each family is over- or under-confident, and whether miscalibration is mostly a global logit scale/shift (Temperature Scaling / a,b recalibration) rather than a pattern that depends on the email.

## Protocol
- Inputs: locked archived probabilities from `xai_cache/test_context.parquet` and validation uncalibrated scores from `val_context.parquet` (built in E011).
- Families: logistic regression, random forest, XGBoost, matched DistilBERT.
- States: uncalibrated and Temperature Scaling.
- Reliability: 15 equal-width and 15 equal-mass bins on the 7,993-row test set.
- OCI: mean predicted-class confidence minus mean accuracy, 1,000 paired bootstrap resamples, seed 20260915.
- Logistic recalibration on validation logits: `y ~ sigmoid(a z + b)` with `LogisticRegression(C=1e6)`, `z = logit(clip(p))`; evaluate ECE of the a,b map on test.

## Command
```bash
.venv/bin/python scripts/xai/run_e012_miscalibration_shape.py
```

## Seed
Bootstrap seed 20260915. Split seed unchanged (20260913).

## Outputs
- `table_XAI1_miscalibration_direction.csv`
- `table_XAI1_reliability_bins.csv`
- `Fig_XAI1_reliability_diagrams.png`
- `Fig_XAI2_confidence_histograms.png`
- `results.json`, `run.log`

## Result
See `table_XAI1_miscalibration_direction.csv` and `results.json`. ECE_uncal and ECE_temp match locked Table 2 to four decimals.

## Interpretation
- `a < 1`: logits too extreme (over-confident); `a > 1`: too timid (under-confident).
- Positive OCI: over-confident on average; negative OCI: under-confident.
- Compare ECE removed by TS versus by the full a,b fit to judge whether scale alone explains most of the gap.

## Limitations
Equal-mass bins can merge when probability mass is highly concentrated near 0/1. OCI uses predicted-class confidence, not class-1 probability alone.
""",
            encoding="utf-8",
        )
        log.info("E012 complete")
        return 0
    except Exception as exc:
        log.error("E012 failed: %s\n%s", exc, traceback.format_exc())
        dump_json(
            exp_dir / "results.json",
            {"experiment": "E012-miscalibration-shape", "status": "FAIL", "error": str(exc)},
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
