# E012 miscalibration shape

## Purpose
Measure whether each family is over- or under-confident, and whether miscalibration is mostly a global logit scale/shift (Temperature Scaling / a,b recalibration) rather than a pattern that depends on the email.

## Protocol
- Inputs: locked archived probabilities from `xai_cache/test_context.parquet` and validation uncalibrated scores from `val_context.parquet` (built in E011).
- Families: logistic regression, random forest, XGBoost, matched DistilBERT.
- States: uncalibrated and Temperature Scaling.
- Reliability: 15 equal-width and 15 equal-mass bins on the 7,993-row test set.
- OCI: mean predicted-class confidence minus mean accuracy, 1,000 paired bootstrap resamples, seed 20260915.
- Logistic recalibration on validation logits: `y ~ sigmoid(a z + b)` with `LogisticRegression(C=1e6)`, `z = logit(clip(p))`; evaluate ECE of the a,b map on test.

## Command
```bash
.venv/bin/python scripts/xai/run_e012_miscalibration_shape.py
```

## Seed
Bootstrap seed 20260915. Split seed unchanged (20260913).

## Outputs
- `table_XAI1_miscalibration_direction.csv`
- `table_XAI1_reliability_bins.csv`
- `Fig_XAI1_reliability_diagrams.png`
- `Fig_XAI2_confidence_histograms.png`
- `results.json`, `run.log`

## Result
See `table_XAI1_miscalibration_direction.csv` and `results.json`. ECE_uncal and ECE_temp match locked Table 2 to four decimals.

## Interpretation
- `a < 1`: logits too extreme (over-confident); `a > 1`: too timid (under-confident).
- Positive OCI: over-confident on average; negative OCI: under-confident.
- Compare ECE removed by TS versus by the full a,b fit to judge whether scale alone explains most of the gap.

## Limitations
Equal-mass bins can merge when probability mass is highly concentrated near 0/1. OCI uses predicted-class confidence, not class-1 probability alone.
