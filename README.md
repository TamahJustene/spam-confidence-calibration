# Confidence Calibration Across Spam-Email Detector Families

Companion code, locked experiment results, and held-out prediction archives for Paper SOP-P02 (Results in Engineering draft): a cross-family empirical study of post-hoc confidence calibration for spam-email detectors.

**Authors:** Justene Nkwagoh Tamah, Lionel Landry Sop Deffo, Elie Tagne Fute

## What this deposit supports

Independent checking of the paper's central null result: after Temperature Scaling, a historical entropy-plus-TF-IDF adaptive calibrator shows no supported ECE gain over a single global temperature for logistic regression, random forest, XGBoost, and matched DistilBERT on a locked 7,993-row held-out test set (1,000 paired bootstrap resamples).

Raw email text is **not** redistributed. Corpus sources are public (SpamAssassin, Enron, Ling-Spam). Prediction archives contain labels and model scores needed to recompute the reported calibration metrics.

## Layout

```text
src/                 # Temperature Scaling, adaptive calibrator, ECE helpers
scripts/             # E006–E010 runners + prediction recompute helper
results/             # Locked experiment JSON / notes (E003, E006–E010)
predictions/         # Held-out prediction archives (.npz); matched + smoke DistilBERT
requirements.txt     # Exact package versions used for the reported runs
LICENSE              # MIT
CITATION.cff
.zenodo.json
```

## Software versions

- scikit-learn 1.9.0
- xgboost 3.4.0
- transformers 5.15.1
- torch 2.13.0+cpu
- numpy / pandas / tqdm as pinned in `requirements.txt`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Recompute ECE / bootstrap CIs from predictions (no corpus needed)

```bash
PYTHONPATH=src python scripts/recompute_from_predictions.py
```

This recomputes uncalibrated / Temperature / adaptive ECE and the adaptive-minus-Temperature 95% bootstrap intervals from the deposited `.npz` archives.

## Full re-runs

Scripts under `scripts/` can retrain detectors if you assemble the Phase-1 unified spam/ham corpus locally. Paths inside those runners still expect a Research-OS-style shared dataset location; for a clean re-run, edit the `DEFAULT_DATA` / `APPLY_ROOT` paths to your local parquet of the public SpamAssassin + Enron + Ling-Spam merge. The prediction archives alone are enough to verify the calibration tables.

## Citation

Please cite the Zenodo DOI for this version once minted, and/or this repository via `CITATION.cff`.
