# E013 residual error diagnosis

## Purpose
Explain the null adaptive-versus-Temperature result by testing whether remaining error after TS still depends on the email (entropy u, semantic ambiguity s, length, source).

## Protocol
- Use archived `p_temp` on the locked 7,993-row test set.
- Subgroup cut points from the validation set: tertiles of u, s, n_words; source mapped to three corpora.
- Subgroups with n < 200 dropped; ECE marked unstable if n < 500.
- Residual test: 5-fold stratified CV (seed 20260916). Base `y ~ z_temp`; extended `y ~ z_temp + standardised covariates + interactions with z_temp`.
- Delta = mean(per-email log-loss_base − log-loss_extended); 95% bootstrap CI over emails (seed 20260915).

## Command
```bash
.venv/bin/python scripts/xai/run_e013_residual_error.py
```

## Seed
Bootstrap 20260915; CV 20260916.

## Outputs
- `table_XAI2_subgroup_gaps.csv`
- `table_XAI3_residual_information.csv`
- `table_XAI3b_residual_source.csv`
- `Fig_XAI3_subgroup_gaps.png`
- `dropped_subgroups.csv`

## Result
See `table_XAI3_residual_information.csv` and `table_XAI3b_residual_source.csv`. stop_and_ask_sop=True.

## Interpretation
If the CI of delta includes 0 for a family, covariates carry no usable extra information for that family, which explains why the adaptive calibrator cannot beat TS. If the CI excludes 0, report to Dr Sop the same day before continuing. ALERT: at least one family/covariate set has delta CI excluding 0 — stop and notify Dr Sop.

## Limitations
Source labels Assassin and SpamAssassin are merged for the three-corpus analysis. Subgroup ECE is unstable for n < 500.
