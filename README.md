# Confidence Calibration Across Spam-Email Detector Families

Companion code, locked experiment results, and held-out prediction archives for Paper SOP-P02 (Results in Engineering draft): a cross-family empirical study of post-hoc confidence calibration for spam-email detectors, with explainability diagnostics (E011–E018) that account for the F1/ECE decoupling and for why a single Temperature Scaling map suffices relative to a historical adaptive calibrator.

**Authors:** Justene Nkwagoh Tamah, Lionel Landry Sop Deffo, Elie Tagne Fute

## What this deposit supports

Independent checking of the paper's central null result: after Temperature Scaling, a historical entropy-plus-TF-IDF adaptive calibrator shows no supported ECE gain over a single global temperature for logistic regression, random forest, XGBoost, and matched DistilBERT on a locked 7,993-row held-out test set (1,000 paired bootstrap resamples).

Aggregated explainability tables and figures (E012–E018) and `results/E018-paper-tables-figures/FINDINGS_SUMMARY.md` document the diagnostic follow-up: miscalibration direction, residual likelihood tests, classical/DistilBERT attributions, and deletion faithfulness.

Version 1.2.0 keeps the locked E006 to E010 numbers. It holds the deletion margin to the class predicted before deletion, removes DistilBERT tokens inside the 256-token window, adds source analyses, and records the author-reviewed feature audit.

Raw email text is **not** redistributed. Fitted models and attribution arrays are **not** redistributed (`xai_cache/` is gitignored). Corpus sources are public (SpamAssassin, Enron, Ling-Spam). Prediction archives contain labels and model scores needed to recompute the reported calibration metrics.

## Layout

```text
src/                 # Temperature Scaling, adaptive calibrator, ECE helpers, xai_utils.py
scripts/             # E006–E010 runners + prediction recompute helper
scripts/xai/         # E011–E018 explainability runners + run_all_xai.py
results/             # Locked experiment JSON / notes (E003, E006–E010) and XAI (E011–E018)
predictions/         # Held-out prediction archives (.npz); matched + smoke DistilBERT
requirements.txt     # Exact package versions used for the locked calibration runs
requirements-xai.txt # Extra pins for shap / captum used in E014–E017
LICENSE              # MIT
CITATION.cff
.zenodo.json
```

## Software versions

- scikit-learn 1.9.0
- xgboost 3.4.0
- transformers 5.15.1
- torch 2.13.0+cpu
- shap 0.54.1 / captum 0.9.0 (explainability only; see `requirements-xai.txt`)
- numpy / pandas / tqdm as pinned in `requirements.txt`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# optional, for local XAI re-runs that need SHAP / Captum:
pip install -r requirements-xai.txt
```

## Recompute ECE / bootstrap CIs from predictions (no corpus needed)

```bash
PYTHONPATH=src python scripts/recompute_from_predictions.py
```

This recomputes uncalibrated / Temperature / adaptive ECE and the adaptive-minus-Temperature 95% bootstrap intervals from the deposited `.npz` archives.

## Explainability pipeline (local corpus + xai_cache required)

```bash
PYTHONPATH=src python scripts/xai/run_all_xai.py
```

`run_all_xai.py` runs E012 to E018 (E016 before E015) (E011 is the reproduction gate and should be run first when rebuilding caches). Intermediate texts, models, and attribution arrays belong in a local `xai_cache/` directory and must not be committed.

## Full re-runs

Scripts under `scripts/` can retrain detectors if you assemble the Phase-1 unified spam/ham corpus locally. Paths inside those runners still expect a Research-OS-style shared dataset location; for a clean re-run, edit the `DEFAULT_DATA` / `APPLY_ROOT` paths to your local parquet of the public SpamAssassin + Enron + Ling-Spam merge. The prediction archives alone are enough to verify the calibration tables.

## Citation

Please cite https://doi.org/10.5281/zenodo.24858835 (all versions), and/or this repository via `CITATION.cff`.
