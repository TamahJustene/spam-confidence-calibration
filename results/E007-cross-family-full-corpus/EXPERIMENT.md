# E007 — Cross-family full-corpus (RF / XGBoost)

| Field | Value |
|-------|-------|
| ID | E007 |
| Date started | 30 September 2026 |
| Date completed | 30 September 2026 |
| Objective | Run the identical E006 protocol for Random Forest and XGBoost so Track B's cross-family decoupling claim is properly powered. |
| Status | completed |

## Protocol (locked to E006)

- Corpus: Phase-1 unified spam/ham, 39,961 rows
- Seed: 20260913
- Split: 28,771 fit / 3,197 calibration-val / 7,993 test
- Calibrators: Temperature Scaling; historical adaptive (entropy + TF-IDF semantic)
- Uncertainty: 1,000 paired bootstrap resamples

## Held-out results (n=7,993)

| Model | Uncal ECE | Temp ECE | Adaptive ECE | Δ Adapt−Temp (95% CI) | F1 |
|-------|-----------|----------|--------------|------------------------|-----|
| random_forest | 0.0896 | 0.0056 | 0.0056 | −0.00003 [−0.00158, +0.00134] | 0.977 |
| xgboost | 0.0279 | 0.0068 | 0.0070 | +0.00011 [−0.00083, +0.00123] | 0.969 |

Exact floats in `results.json`. Neither family shows a supported adaptive advantage over Temperature Scaling. Uncalibrated ECE differs from LR (0.057) while F1 remains high — consistent with Track B decoupling.

## Supervisor source

`00_control/feedback/2026-09-15-day1-checkpoint-response.txt` (Day 2 action)
