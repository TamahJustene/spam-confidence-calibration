# E014 classical attributions

## Purpose
Identify which TF-IDF features LR, RF and XGBoost rely on, and whether confident errors are more concentrated than confident correct predictions.

## Protocol
- Explanation sets drawn once (seed 20260914) and cached in `xai_cache/explain_sets.json`.
- LR: exact `coef_j * x_j` logit contributions.
- XGBoost: `shap.TreeExplainer(..., model_output="raw")`.
- RF: `shap.TreeExplainer` on spam-class probability. Timed >3s/email, so S_rand reduced to 300 and other sets to 100.
- Attributions explain the uncalibrated margin; Temperature Scaling only rescales logits by 1/T, so feature rankings do not change.

## Command
```bash
.venv/bin/python scripts/xai/run_e014_classical_attributions.py
```

## Outputs
See `results.json`.

## Limitations
RF uses reduced explanation-set sizes. Attributions are associations, not causal effects.
