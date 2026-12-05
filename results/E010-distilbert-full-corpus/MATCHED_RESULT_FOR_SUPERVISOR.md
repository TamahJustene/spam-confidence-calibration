# Matched DistilBERT (E010) for Dr Sop

Required by the 13 October 2026 review. DistilBERT was fine-tuned on the E006 fit split (28,771 rows, seed 20260913), same E002 hyperparameters (2 epochs, lr 2e-5, max length 256, warmup 0.1, effective batch 16). Calibrators fit on the 3,197-row validation partition. Test: 7,993 rows, 1,000 paired bootstrap resamples.

The smoke DistilBERT row is no longer the headline. It remains a labelled secondary comparison.

## Matched test row

| Family | Uncal ECE | Temp ECE | Adaptive ECE | Δ Adapt−Temp (95% CI) | F1 | PR-AUC | MCC |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| DistilBERT (matched, E010) | 0.0070 | 0.0038 | 0.0039 | +0.00010 [−0.00048, +0.00148] | 0.991 | 0.999 | 0.984 |

Uncalibrated ECE 95% CI [0.0056, 0.0092]. Temperature [0.0027, 0.0059]. Adaptive [0.0032, 0.0062]. Fitted temperature 1.53.

## What this does to the contribution

The smoke-checkpoint adaptive edge (Δ −0.00308, CI excluding zero) does not survive matched training. On the comparable 28,771-row fit the adaptive−Temperature interval includes zero, as it already did for LR, RF, and XGBoost.

Recommended wording, pending his choice of the two versions: properly powered cross-family empirical study of post-hoc calibration for spam-email detectors; F1/PR-AUC/MCC/ROC-AUC remain high while uncalibrated ECE varies; Temperature Scaling closes nearly all of the gap; no demonstrable extra benefit from the historical adaptive calibrator, including on matched DistilBERT.

Do not rewrite the manuscript until he confirms that wording.
