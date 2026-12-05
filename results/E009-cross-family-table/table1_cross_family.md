# Table 1 — Cross-family full-corpus calibration (Track B)

Protocol: 39,961-row Phase-1 spam/ham; seed 20260913; fit/val/test 28,771 / 3,197 / 7,993; 1,000 paired bootstrap resamples.

| Family | Uncal ECE | Temp ECE | Adaptive ECE | Δ Adapt−Temp (95% CI) | F1 | PR-AUC | MCC |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| logistic_regression | 0.0567 | 0.0080 | 0.0082 | +0.00022 [-0.00091, +0.00081] | 0.977 | 0.997 | 0.961 |
| random_forest | 0.0896 | 0.0056 | 0.0056 | -0.00003 [-0.00158, +0.00134] | 0.977 | 0.995 | 0.960 |
| xgboost | 0.0279 | 0.0068 | 0.0070 | +0.00011 [-0.00083, +0.00123] | 0.969 | 0.996 | 0.947 |
| distilbert | 0.0163 | 0.0137 | 0.0106 | -0.00308 [-0.00549, -0.00032] | 0.967 | 0.996 | 0.943 |

## LR train-size confound (same 7,993-row test)

- Uncalibrated ECE, fit n=6,400 from fit partition: 0.1164
- Uncalibrated ECE, fit n=28,771: 0.0567
- Full−small Δ ECE (95% CI): -0.05966 [-0.06210, -0.05726]
