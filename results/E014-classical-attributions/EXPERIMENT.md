# E014 classical attributions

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
