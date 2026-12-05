# Day-4 cross-family table for Dr Sop

**Project:** SOP-P02-A / P02-phishing-confidence-calibration  
**Date:** 30 September 2026  
**Response to:** letter of 15 September 2026 (Days 2–4)

## Protocol (identical across families)

Phase-1 spam/ham corpus, 39,961 rows. Seed 20260913. Stratified 28,771 fit / 3,197 calibration-validation / 7,993 held-out test. Calibrators fit on validation predictions only. Uncertainty: 1,000 paired bootstrap resamples.

DistilBERT uses the existing E002 smoke checkpoint (no new fine-tune), scored on the same held-out split.

## Table 1 — Cross-family calibration

| Family | Uncal ECE | Temp ECE | Adaptive ECE | Δ Adapt−Temp (95% CI) | F1 | PR-AUC | MCC |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| logistic_regression | 0.0567 | 0.0080 | 0.0082 | +0.00022 [−0.00091, +0.00081] | 0.977 | 0.997 | 0.961 |
| random_forest | 0.0896 | 0.0056 | 0.0056 | −0.00003 [−0.00158, +0.00134] | 0.977 | 0.995 | 0.960 |
| xgboost | 0.0279 | 0.0068 | 0.0070 | +0.00011 [−0.00083, +0.00123] | 0.969 | 0.996 | 0.947 |
| distilbert | 0.0163 | 0.0137 | 0.0106 | −0.00308 [−0.00549, −0.00032] | 0.967 | 0.996 | 0.943 |

Machine-readable copy: `06_experiments/E009-cross-family-table/table1_cross_family.json`

## What this supports

1. **Cross-family decoupling holds under power.** F1 stays high (0.967–0.977) while uncalibrated ECE ranges from 0.016 (DistilBERT) to 0.090 (RF). Discrimination and calibration are not the same quantity across families.
2. **Temperature Scaling remains the practical default for classical detectors.** For LR, RF, and XGBoost the adaptive−Temperature interval includes zero; Temperature already brings ECE near 0.006–0.008.
3. **DistilBERT is the one nuance for framing.** On this smoke-trained checkpoint rescored at full-test size, adaptive beats Temperature by a small but CI-excluding-zero margin (about 0.003 ECE). Uncalibrated DistilBERT was already well calibrated (0.016), so the absolute headroom is small. Before rewriting the manuscript I recommend deciding whether the contribution statement stays “no demonstrable adaptive benefit” (classical families + overall engineering recommendation) or softens to “no material adaptive benefit for classical detectors; a small residual adaptive gain appears for DistilBERT under this checkpoint.”
4. **ECE drop E001→E006 is mostly train size, not only test size.** On the same 7,993-row test set, LR fit on 6,400 fit-partition rows has uncalibrated ECE 0.116; LR fit on 28,771 has 0.057. Full−small Δ = −0.060, 95% CI [−0.062, −0.057]. Quiet test estimation alone does not explain the drop.

## Artifacts

- E007: `06_experiments/E007-cross-family-full-corpus/`
- E008: `06_experiments/E008-distilbert-rescore-lr-confound/`
- Table: `06_experiments/E009-cross-family-table/`

Awaiting your read of Table 1 and the DistilBERT nuance before the Day-5 Track B manuscript rewrite.
