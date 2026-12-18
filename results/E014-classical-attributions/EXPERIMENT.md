# E014 classical attributions

## Purpose
Identify which TF-IDF features LR, RF and XGBoost rely on, and whether confident errors are more concentrated than confident correct predictions.

## Protocol
- Explanation sets drawn once (seed 20260914) and cached in `xai_cache/explain_sets.json`.
- LR: exact `coef_j * x_j` logit contributions.
- XGBoost: `shap.TreeExplainer(..., model_output="raw")`.
- RF (A5 fix): interventional `TreeExplainer` with `model_output="probability"`, dense float64 background (n=100), `check_additivity=True`, class-1 axis. Path-dependent attributions discarded.
- Spearman(C5, confidence) drops non-finite C5 rows (all-zero attribution) and reports n dropped (A1).
- RF explanation-set sizes: S_rand=150, other=100 (≥100 random per Sop A5).
- Attributions explain the uncalibrated margin; Temperature Scaling only rescales logits by 1/T.

## Command
```bash
.venv/bin/python scripts/xai/run_e014_classical_attributions.py
```

## Key numbers (2026-12-18 re-run)
- LR Spearman(C5, conf) = -0.115 (n=999 after dropping 1 all-zero row); CI [-0.180, -0.049].
- XGB Spearman = 0.517; conf_err not more concentrated than conf_ok (Cliffs C5 = -0.54).
- RF abs SHAP magnitudes O(0.1) after interventional fix.

## Limitations
RF uses reduced explanation-set sizes relative to LR/XGB. Attributions are associations, not causal effects. Confident-error n≈40–50: medians informative, tests weak.
