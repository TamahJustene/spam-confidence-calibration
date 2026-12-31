#!/usr/bin/env python3
"""E014: classical model attributions (LR exact; XGB/RF TreeSHAP)."""

from __future__ import annotations

import logging
import re
import sys
import time
import traceback
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "src"))

from xai_utils import (  # noqa: E402
    SEED_BOOTSTRAP_XAI,
    SEED_EXPLAIN_SETS,
    attribution_concentration,
    attribution_entropy,
    bootstrap_ci_mean_diff,
    cliffs_delta,
    dump_json,
    load_json,
    predicted_confidence,
    project_roots,
)

CLASSICAL = ("logistic_regression", "random_forest", "xgboost")


def setup_log(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("e014")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(path, mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def build_explain_sets(test: pd.DataFrame, cache: Path, log: logging.Logger) -> dict:
    path = cache / "explain_sets.json"
    if path.exists():
        log.info("Reusing %s", path.name)
        return load_json(path)

    rng_seed = SEED_EXPLAIN_SETS
    labels = test["label"].to_numpy()
    idx_all = np.arange(len(test))
    s_rand, _ = train_test_split(
        idx_all, train_size=1000, stratify=labels, random_state=rng_seed
    )
    s_rand = sorted(int(i) for i in s_rand)

    sets: dict = {"S_rand": s_rand, "families": {}, "notes": {}}
    for fam in list(CLASSICAL) + ["distilbert_matched"]:
        p = test[f"{fam}_temperature"].to_numpy()
        conf = predicted_confidence(p)
        pred = (p >= 0.5).astype(int)
        y = labels
        correct = pred == y
        conf_err = np.where((conf >= 0.9) & (~correct))[0]
        conf_ok_pool = np.where((conf >= 0.9) & correct)[0]
        unc_pool = np.where(conf < 0.7)[0]

        rng = np.random.default_rng(rng_seed + hash(fam) % 10000)
        def sample(pool, k):
            pool = np.asarray(pool)
            if len(pool) == 0:
                return []
            if len(pool) <= k:
                return sorted(int(i) for i in pool)
            return sorted(int(i) for i in rng.choice(pool, size=k, replace=False))

        sets["families"][fam] = {
            "S_conf_err": sorted(int(i) for i in conf_err),
            "S_conf_ok": sample(conf_ok_pool, 300),
            "S_unc": sample(unc_pool, 300),
            "n_conf_err": int(len(conf_err)),
            "n_conf_ok_pool": int(len(conf_ok_pool)),
            "n_unc_pool": int(len(unc_pool)),
        }
        log.info(
            "%s conf_err=%d conf_ok_pool=%d unc_pool=%d",
            fam,
            len(conf_err),
            len(conf_ok_pool),
            len(unc_pool),
        )

    # Interventional RF TreeSHAP is ~0.5s/email after A5 fix; keep ≥100 random.
    sets["rf_reduction"] = {
        "applied": True,
        "S_rand_size": 150,
        "other_size": 100,
        "reason": "Interventional TreeSHAP (~0.5s/email); ≥100 random emails per Sop A5",
    }
    dump_json(path, sets)
    return sets


def lr_attributions(pipe, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    X = vec.transform(texts)
    # coef shape (1, n_features); contributions to logit
    coef = clf.coef_.ravel()
    # dense contributions only for speed on sparse rows
    attrs = np.zeros((len(texts), len(coef)), dtype=float)
    for i in range(len(texts)):
        row = X[i]
        idx = row.indices
        vals = row.data
        attrs[i, idx] = coef[idx] * vals
    return attrs, np.asarray(vec.get_feature_names_out())


def xgb_attributions(pipe, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    X = vec.transform(texts)
    explainer = shap.TreeExplainer(clf, model_output="raw")
    sv = np.asarray(explainer.shap_values(X), dtype=float)
    return sv, np.asarray(vec.get_feature_names_out())


def rf_attributions(
    pipe,
    texts: list[str],
    background_texts: list[str],
    log: logging.Logger,
    *,
    checkpoint: Path | None = None,
    need_indices: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Interventional TreeSHAP on spam-class probability (A5-validated)."""
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    feat = np.asarray(vec.get_feature_names_out())
    bg = vec.transform(background_texts).toarray().astype(np.float64)
    log.info("RF TreeSHAP interventional background n=%d dtype=%s", bg.shape[0], bg.dtype)
    explainer = shap.TreeExplainer(
        clf,
        data=bg,
        feature_perturbation="interventional",
        model_output="probability",
    )
    chunk = 20
    parts: list[np.ndarray] = []
    start0 = 0
    t0 = time.time()
    if checkpoint is not None and checkpoint.exists() and need_indices is not None:
        blob = np.load(checkpoint, allow_pickle=True)
        cached_need = [int(i) for i in blob["indices"]]
        if cached_need == list(need_indices) and str(blob.get("method", "")) == "interventional_probability":
            parts = [blob["attributions"]]
            start0 = int(blob["n_done"])
            log.info("Resuming RF SHAP from checkpoint n_done=%d", start0)
        else:
            log.info("RF checkpoint mismatch/method stale; starting fresh")
            checkpoint.unlink()
    for start in range(start0, len(texts), chunk):
        batch = texts[start : start + chunk]
        X = vec.transform(batch).toarray().astype(np.float64)
        sv = explainer.shap_values(X, check_additivity=True)
        sv = np.asarray(sv, dtype=float)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        parts.append(sv)
        done = min(start + chunk, len(texts))
        attrs_so_far = np.vstack(parts)
        if checkpoint is not None and need_indices is not None:
            np.savez_compressed(
                checkpoint,
                indices=np.asarray(need_indices),
                attributions=attrs_so_far,
                feature_names=feat,
                n_done=np.asarray([done]),
                method=np.asarray(["interventional_probability"]),
            )
        log.info(
            "RF SHAP progress %d/%d (%.1fs elapsed, %.2fs/email)",
            done,
            len(texts),
            time.time() - t0,
            (time.time() - t0) / max(done - start0, 1),
        )
    attrs = np.vstack(parts)
    log.info(
        "RF SHAP n=%d elapsed=%.1fs (%.2fs/email) absmax=%.4g",
        len(texts),
        time.time() - t0,
        (time.time() - t0) / max(len(texts), 1),
        float(np.max(np.abs(attrs))),
    )
    return attrs, feat
def summarize_email_attrs(attrs: np.ndarray, feature_names: np.ndarray) -> list[dict]:
    rows = []
    for i in range(attrs.shape[0]):
        a = attrs[i]
        abs_a = np.abs(a)
        order = np.argsort(abs_a)[::-1]
        top10 = [
            {
                "feature": str(feature_names[j]),
                "attribution": float(a[j]),
            }
            for j in order[:10]
        ]
        rows.append(
            {
                "C5": attribution_concentration(a, 5),
                "C20": attribution_concentration(a, 20),
                "H": attribution_entropy(a),
                "top10": top10,
            }
        )
    return rows


def _feature_present(text: str, feature: str) -> bool:
    parts = str(feature).split()
    low = text.lower()
    return all(re.search(rf"\b{re.escape(p.lower())}\b", low) for p in parts)


def global_top20(attrs: np.ndarray, feature_names: np.ndarray, texts: list[str], *, presence_direction: bool) -> pd.DataFrame:
    """Rank by mean absolute attribution. Tree-model direction uses only emails that contain the feature."""
    mean_abs = np.mean(np.abs(attrs), axis=0)
    mean_signed = np.mean(attrs, axis=0)
    order = np.argsort(mean_abs)[::-1][:20]
    rows = []
    for rank, j in enumerate(order, start=1):
        feat = str(feature_names[j])
        if presence_direction:
            present = np.array([_feature_present(t, feat) for t in texts], dtype=bool)
            n_present = int(present.sum())
            signed = float(np.mean(attrs[present, j])) if n_present else float("nan")
            direction_basis = "emails_containing_feature"
        else:
            n_present = int(sum(_feature_present(t, feat) for t in texts))
            signed = float(mean_signed[j])
            direction_basis = "all_explained_emails"
        rows.append(
            {
                "rank": rank,
                "feature": feat,
                "mean_abs_attribution": float(mean_abs[j]),
                "mean_attribution": float(mean_signed[j]),
                "mean_attribution_for_direction": signed,
                "n_emails_with_feature": n_present,
                "direction_basis": direction_basis,
                "direction": ("spam" if signed > 0 else "ham") if signed == signed else "unclear",
            }
        )
    return pd.DataFrame(rows)


def save_fig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    roots = project_roots()
    exp_dir = roots["experiments"] / "E014-classical-attributions"
    cache = roots["xai_cache"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = setup_log(exp_dir / "run.log")

    try:
        test = pd.read_parquet(cache / "test_context.parquet")
        sets = build_explain_sets(test, cache, log)
        texts_all = test["text"].tolist()

        pipelines = {
            fam: joblib.load(cache / f"pipeline_{fam}.joblib") for fam in CLASSICAL
        }

        all_global = []
        conc_rows = []
        compare_rows = []
        top_plot = {}
        scatter = {}

        for fam in CLASSICAL:
            log.info("=== %s ===", fam)
            fam_sets = sets["families"][fam]
            if fam == "random_forest":
                s_rand = sets["S_rand"][: sets["rf_reduction"]["S_rand_size"]]
                s_ok = fam_sets["S_conf_ok"][: sets["rf_reduction"]["other_size"]]
                s_unc = fam_sets["S_unc"][: sets["rf_reduction"]["other_size"]]
                s_err = fam_sets["S_conf_err"]  # all confident errors (usually few)
            else:
                s_rand = sets["S_rand"]
                s_ok = fam_sets["S_conf_ok"]
                s_unc = fam_sets["S_unc"]
                s_err = fam_sets["S_conf_err"]

            # Unique indices to explain once
            need = sorted(set(s_rand) | set(s_ok) | set(s_unc) | set(s_err))
            texts = [texts_all[i] for i in need]
            attr_path = cache / f"attrs_{fam}.npz"
            if attr_path.exists():
                log.info("Reusing cached attributions %s", attr_path.name)
                blob = np.load(attr_path, allow_pickle=True)
                cached_idx = [int(i) for i in blob["indices"]]
                if cached_idx == need:
                    attrs = blob["attributions"]
                    feat = blob["feature_names"]
                else:
                    log.info("Cache index set differs; recomputing %s", fam)
                    attr_path.unlink()
                    attrs = feat = None
            else:
                attrs = feat = None

            if attrs is None:
                log.info("Explaining %d emails for %s", len(need), fam)
                if fam == "logistic_regression":
                    attrs, feat = lr_attributions(pipelines[fam], texts)
                elif fam == "xgboost":
                    attrs, feat = xgb_attributions(pipelines[fam], texts)
                else:
                    ckpt = cache / "attrs_random_forest.partial.npz"
                    # Background: 100 stratified-ish emails from S_rand (not the explained set).
                    bg_pool = [i for i in sets["S_rand"] if i not in set(need)]
                    if len(bg_pool) < 50:
                        bg_pool = list(sets["S_rand"])
                    rng_bg = np.random.default_rng(SEED_EXPLAIN_SETS)
                    bg_idx = sorted(
                        int(i)
                        for i in rng_bg.choice(bg_pool, size=min(100, len(bg_pool)), replace=False)
                    )
                    bg_texts = [texts_all[i] for i in bg_idx]
                    attrs, feat = rf_attributions(
                        pipelines[fam],
                        texts,
                        bg_texts,
                        log,
                        checkpoint=ckpt,
                        need_indices=need,
                    )
                    if ckpt.exists():
                        ckpt.unlink()
                np.savez_compressed(
                    attr_path,
                    indices=np.asarray(need),
                    attributions=attrs,
                    feature_names=feat,
                    method=np.asarray(
                        ["interventional_probability"] if fam == "random_forest" else ["native"]
                    ),
                )

            idx_map = {global_i: local_i for local_i, global_i in enumerate(need)}

            # S_rand global top
            rand_local = [idx_map[i] for i in s_rand]
            g = global_top20(
                attrs[rand_local],
                feat,
                [texts_all[i] for i in s_rand],
                presence_direction=fam in ("random_forest", "xgboost"),
            )
            g.insert(0, "family", fam)
            all_global.append(g)
            top_plot[fam] = g

            # per-email stats on S_rand
            p_temp = test[f"{fam}_temperature"].to_numpy()
            conf = predicted_confidence(p_temp)
            c5_rand = []
            for gi in s_rand:
                a = attrs[idx_map[gi]]
                c5 = attribution_concentration(a, 5)
                h = attribution_entropy(a)
                c5_rand.append(c5)
                conc_rows.append(
                    {
                        "family": fam,
                        "set": "S_rand",
                        "test_idx": int(gi),
                        "C5": c5,
                        "C20": attribution_concentration(a, 20),
                        "H": h,
                        "confidence": float(conf[gi]),
                    }
                )
            c5_arr = np.asarray(c5_rand, dtype=float)
            conf_arr = conf[np.asarray(s_rand)]
            finite = np.isfinite(c5_arr) & np.isfinite(conf_arr)
            n_dropped_nan = int((~finite).sum())
            if n_dropped_nan:
                log.info(
                    "%s: dropping %d S_rand emails with non-finite C5 before Spearman "
                    "(usually all-zero attribution rows)",
                    fam,
                    n_dropped_nan,
                )
            c5_fin = c5_arr[finite]
            conf_fin = conf_arr[finite]
            if len(c5_fin) >= 3:
                rho, pval = spearmanr(c5_fin, conf_fin)
            else:
                rho, pval = np.nan, np.nan
            # bootstrap CI for spearman
            rng = np.random.default_rng(SEED_BOOTSTRAP_XAI)
            boots = []
            for _ in range(1000):
                if len(c5_fin) == 0:
                    break
                b = rng.integers(0, len(c5_fin), size=len(c5_fin))
                r, _ = spearmanr(c5_fin[b], conf_fin[b])
                if np.isfinite(r):
                    boots.append(r)
            lo, hi = np.quantile(boots, [0.025, 0.975]) if boots else (np.nan, np.nan)

            # conf_err vs conf_ok
            def stats_for(indices, set_name):
                out_c5, out_h = [], []
                for gi in indices:
                    if gi not in idx_map:
                        continue
                    a = attrs[idx_map[gi]]
                    out_c5.append(attribution_concentration(a, 5))
                    out_h.append(attribution_entropy(a))
                    conc_rows.append(
                        {
                            "family": fam,
                            "set": set_name,
                            "test_idx": int(gi),
                            "C5": out_c5[-1],
                            "C20": attribution_concentration(a, 20),
                            "H": out_h[-1],
                            "confidence": float(conf[gi]),
                        }
                    )
                return np.asarray(out_c5, float), np.asarray(out_h, float)

            c5_err, h_err = stats_for(s_err, "S_conf_err")
            c5_ok, h_ok = stats_for(s_ok, "S_conf_ok")
            stats_for(s_unc, "S_unc")

            row = {
                "family": fam,
                "n_S_rand": len(s_rand),
                "n_S_rand_spearman": int(finite.sum()),
                "n_S_rand_dropped_nan_c5": n_dropped_nan,
                "n_S_conf_err": len(s_err),
                "n_S_conf_ok": len(s_ok),
                "spearman_C5_confidence": float(rho) if rho == rho else np.nan,
                "spearman_ci_low": float(lo),
                "spearman_ci_high": float(hi),
                "spearman_pvalue": float(pval) if pval == pval else np.nan,
            }
            if len(c5_err) < 20:
                row.update(
                    {
                        "conf_err_vs_ok_test": "not_possible",
                        "note": f"S_conf_err has {len(c5_err)} emails (<20); qualitative only",
                        "C5_err_median": float(np.nanmedian(c5_err)) if len(c5_err) else np.nan,
                        "C5_ok_median": float(np.nanmedian(c5_ok)) if len(c5_ok) else np.nan,
                        "H_err_median": float(np.nanmedian(h_err)) if len(h_err) else np.nan,
                        "H_ok_median": float(np.nanmedian(h_ok)) if len(h_ok) else np.nan,
                    }
                )
                log.info("%s: conf_err n=%d <20 — no Cliff test", fam, len(c5_err))
            else:
                d_c5 = cliffs_delta(c5_err, c5_ok)
                d_h = cliffs_delta(h_err, h_ok)
                diff_c5, lo_c5, hi_c5 = bootstrap_ci_mean_diff(c5_err, c5_ok)
                diff_h, lo_h, hi_h = bootstrap_ci_mean_diff(h_err, h_ok)
                row.update(
                    {
                        "conf_err_vs_ok_test": "done",
                        "C5_err_median": float(np.median(c5_err)),
                        "C5_ok_median": float(np.median(c5_ok)),
                        "C5_cliffs_delta": d_c5,
                        "C5_mean_diff": diff_c5,
                        "C5_diff_ci_low": lo_c5,
                        "C5_diff_ci_high": hi_c5,
                        "H_err_median": float(np.median(h_err)),
                        "H_ok_median": float(np.median(h_ok)),
                        "H_cliffs_delta": d_h,
                        "H_mean_diff": diff_h,
                        "H_diff_ci_low": lo_h,
                        "H_diff_ci_high": hi_h,
                    }
                )
            compare_rows.append(row)
            scatter[fam] = (conf[s_rand], np.asarray(c5_rand, float))

        pd.concat(all_global, ignore_index=True).to_csv(
            exp_dir / "table_XAI4_global_top_features.csv", index=False
        )
        pd.DataFrame(conc_rows).to_csv(exp_dir / "table_XAI4_concentration_per_email.csv", index=False)
        pd.DataFrame(compare_rows).to_csv(exp_dir / "table_XAI4_set_comparisons.csv", index=False)

        # Fig XAI4
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
        for ax, fam in zip(axes, CLASSICAL):
            g = top_plot[fam].sort_values("mean_abs_attribution")
            colors = ["#F58518" if d == "spam" else "#4C78A8" for d in g["direction"]]
            bar_vals = g["mean_attribution_for_direction"] if fam != "logistic_regression" else g["mean_attribution"]
            ax.barh(g["feature"], bar_vals, color=colors)
            if fam != "logistic_regression":
                ax.set_xlabel("Mean attribution when the feature is present")
            ax.axvline(0, color="0.5", lw=1)
            if fam == "logistic_regression":
                ax.set_xlabel("Mean attribution")
            ax.tick_params(axis="y", labelsize=7)
            short = {"logistic_regression": "LR", "random_forest": "RF", "xgboost": "XGB"}[fam]
            ax.text(0.02, 1.02, short, transform=ax.transAxes, fontsize=10)
        save_fig(fig, exp_dir / "Fig_XAI4_top_features.png")

        # Fig XAI5
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.0))
        for ax, fam in zip(axes, CLASSICAL):
            conf_s, c5_s = scatter[fam]
            ax.scatter(conf_s, c5_s, s=12, alpha=0.5, color="#4C78A8")
            if len(conf_s) > 2:
                coef = np.polyfit(conf_s, c5_s, 1)
                xs = np.linspace(conf_s.min(), conf_s.max(), 50)
                ax.plot(xs, np.polyval(coef, xs), color="#F58518", lw=1.5)
            ax.set_xlabel("Calibrated confidence")
            ax.set_ylabel("C5")
            short = {"logistic_regression": "LR", "random_forest": "RF", "xgboost": "XGB"}[fam]
            ax.text(0.02, 1.02, short, transform=ax.transAxes, fontsize=10)
        save_fig(fig, exp_dir / "Fig_XAI5_concentration_vs_confidence.png")

        results = {
            "experiment": "E014-classical-attributions",
            "purpose": "Feature attributions for LR/RF/XGB; concentration vs confidence; conf_err vs conf_ok.",
            "note_margin": "Attributions explain the uncalibrated margin/logit; TS only rescales by 1/T so feature rankings are unchanged.",
            "rf_reduction": sets.get("rf_reduction"),
            "family_set_sizes": {f: sets["families"][f]["n_conf_err"] for f in CLASSICAL},
            "comparisons": compare_rows,
            "outputs": [
                "table_XAI4_global_top_features.csv",
                "table_XAI4_concentration_per_email.csv",
                "table_XAI4_set_comparisons.csv",
                "Fig_XAI4_top_features.png",
                "Fig_XAI5_concentration_vs_confidence.png",
            ],
        }
        dump_json(exp_dir / "results.json", results)
        (exp_dir / "EXPERIMENT.md").write_text(
            """# E014 classical attributions

## Purpose
Identify which TF-IDF features LR, RF and XGBoost rely on, and whether confident errors are more concentrated than confident correct predictions.

## Protocol
- Explanation sets drawn once (seed 20260914) and cached in `xai_cache/explain_sets.json`.
- LR: exact `coef_j * x_j` logit contributions.
- XGBoost: `shap.TreeExplainer(..., model_output="raw")`.
- RF: interventional `TreeExplainer` with `model_output="probability"`, `check_additivity=True`, class-1 axis, dense float64 (A5 fix). ≥100 random emails.
- Spearman(C5, confidence) drops emails with non-finite C5 (all-zero attribution rows) and reports n dropped.
- Attributions explain the uncalibrated margin; Temperature Scaling only rescales logits by 1/T, so feature rankings do not change.

## Command
```bash
.venv/bin/python scripts/xai/run_e014_classical_attributions.py
```

## Outputs
See `results.json`.

## Limitations
RF uses reduced explanation-set sizes. Attributions are associations, not causal effects.
""",
            encoding="utf-8",
        )
        log.info("E014 complete")
        return 0
    except Exception as exc:
        log.error("E014 failed: %s\n%s", exc, traceback.format_exc())
        dump_json(exp_dir / "results.json", {"status": "FAIL", "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
