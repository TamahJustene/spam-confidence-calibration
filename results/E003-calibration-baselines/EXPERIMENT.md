# E003 — Calibration baselines on DistilBERT

| Field | Value |
|-------|-------|
| ID | E003 |
| Date | 2026-08-23 |
| Objective | Post-hoc calibration baselines on E002 DistilBERT probabilities |
| Base | E002 checkpoint; val fit n=320, test eval n=800 |
| Methods | Temperature, Platt, Isotonic, Beta, Label Smoothing (1-epoch finetune) |
| Code | `05_code/phishing-calibration/scripts/run_e003_calibration_baselines.py` |
| Status | done (smoke) |

## Test ECE (15 bins)

| Method | Acc | F1 | AUC | ECE |
|--------|-----|----|-----|-----|
| Uncalibrated | 0.969 | 0.968 | 0.995 | 0.023 |
| Temperature (T=1.29) | 0.969 | 0.968 | 0.995 | **0.018** |
| Platt | 0.966 | 0.966 | 0.995 | 0.024 |
| Isotonic | 0.963 | 0.962 | 0.988 | 0.022 |
| Beta | 0.963 | 0.962 | 0.995 | 0.024 |
| Label smoothing | 0.969 | 0.968 | 0.994 | 0.046 |

## Observations
- DistilBERT was already near XGBoost-level calibration (ECE 0.023). Gains are modest.
- Temperature scaling gives the best test ECE without changing Acc/F1.
- Isotonic fits validation almost perfectly but does not transfer; small F1 drop on test.
- One-epoch label smoothing (eps=0.1) did not improve ECE on this smoke.

## Conclusion
Standard calibration baselines are implemented and measured. Next: information-theoretic adaptive calibrator (E004) on the same protocol, ideally on a model with higher miscalibration (e.g. classic LR probs) for clearer contrast.
