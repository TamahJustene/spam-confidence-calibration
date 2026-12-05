# E008 — DistilBERT large held-out rescore + LR train-size confound

| Field | Value |
|-------|-------|
| ID | E008 |
| Date completed | 30 September 2026 |
| Status | completed |

## DistilBERT (existing E002 checkpoint; no retrain)

Scored on E006 split (val 3,197 / test 7,993), seed 20260913.

| Method | ECE | F1 |
|--------|-----|-----|
| Uncalibrated | 0.0163 | 0.967 |
| Temperature | 0.0137 | 0.967 |
| Adaptive | 0.0106 | 0.967 |
| Δ Adapt−Temp (95% CI) | −0.00308 [−0.00549, −0.00032] | — |

Note: DistilBERT was fine-tuned on the E002 smoke subset (seed 42, n=4,000). Some overlap with the new test partition is possible; calibration bootstrap on this large slice is the primary claim, not discrimination.

## LR train-size confound (same 7,993-row test)

| Fit size | Source | Uncalibrated ECE |
|----------|--------|------------------|
| 6,400 | Stratified sample from E006 fit only | 0.1164 |
| 28,771 | Full E006 fit | 0.0567 |
| Full − small Δ (95% CI) | | −0.0597 [−0.0621, −0.0573] |

Interpretation: on a fixed large test set, increasing classifier train size from 6,400 to 28,771 halves uncalibrated ECE. The E001→E006 ECE drop (0.121→0.057) is therefore dominated by train-size / classifier fit, not only by quieter ECE estimation on a larger test set.
