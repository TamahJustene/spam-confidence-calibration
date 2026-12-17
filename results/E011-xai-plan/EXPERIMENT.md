# E011 XAI plan / reproduction gate

## Purpose
Prove that the locked prediction archives can be rebuilt from `unified.parquet` and the E010 DistilBERT checkpoint before any explainability experiment starts. Preregister H1–H5.

## Protocol
- Preprocess: drop missing text/label; truncate text to 8,000 characters.
- Split: import `make_split` from locked `run_e007` with seed 20260913; assert 28,771 / 3,197 / 7,993.
- Align `y_test` to archives for LR, RF, XGBoost, matched DistilBERT.
- Refit classical pipelines; assert max |Δp| ≤ 1e-5 and |ΔT| ≤ 1e-4.
- Rescore DistilBERT checkpoint; assert max |Δp| ≤ 1e-3 and |ΔT| ≤ 1e-4.
- Cache pipelines and `test_context.parquet` / `val_context.parquet` under `xai_cache/` only.

## Command
```bash
.venv/bin/python scripts/xai/run_e011_reproduction_gate.py
```

## Seed
20260913

## Outputs
- `PREREGISTRATION.md`
- `REPRODUCTION_GATE.json`
- `results.json`, `run.log`, `EXPERIMENT.md`
- caches in `05_code/phishing-calibration/xai_cache/` (not committed)

## Result
See `REPRODUCTION_GATE.json` status field.

## Interpretation
A PASS unlocks E012–E018. Any FAIL stops the XAI programme until Dr Sop reviews the failing numbers.

## Limitations
`dataset_name` uses Assassin and SpamAssassin as separate labels; both are SpamAssassin-family sources.
