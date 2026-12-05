#!/usr/bin/env python3
"""E006: full-corpus LR calibration with paired bootstrap uncertainty.

This is a pre-specified power check for the historical adaptive calibrator.  It
does not claim to test cross-model disagreement or phishing-only generalization.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calibration import AdaptiveInfoCalibrator, TemperatureScaler
from metrics import ece_binary, eval_probs

APPLY_ROOT = Path(__file__).resolve().parents[7]
DEFAULT_DATA = APPLY_ROOT / "_shared" / "datasets" / "phishing-phase1" / "unified.parquet"
EXP_DIR = Path(__file__).resolve().parents[3] / "06_experiments" / "E006-full-corpus-bootstrap"


def bootstrap_delta(
    y_true: np.ndarray,
    temp_prob: np.ndarray,
    adaptive_prob: np.ndarray,
    *,
    n_resamples: int,
    seed: int,
) -> dict:
    """Paired percentile bootstrap for ECE(adaptive) - ECE(temperature)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        index = rng.integers(0, n, size=n)
        values[i] = ece_binary(y_true[index], adaptive_prob[index]) - ece_binary(
            y_true[index], temp_prob[index]
        )
    observed = ece_binary(y_true, adaptive_prob) - ece_binary(y_true, temp_prob)
    return {
        "metric": "ECE15(adaptive) - ECE15(temperature)",
        "observed_delta": float(observed),
        "n_resamples": n_resamples,
        "seed": seed,
        "percentile_95_ci": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
        "two_sided_sign_fraction": float(2 * min(np.mean(values <= 0), np.mean(values >= 0))),
        "bootstrap_deltas": values.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--seed", type=int, default=20260913)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--out-dir", type=Path, default=EXP_DIR)
    args = parser.parse_args()

    df = pd.read_parquet(args.data).dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.slice(0, 8000)
    df["label"] = df["label"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"].tolist(), df["label"].to_numpy(), test_size=0.20, stratify=df["label"], random_state=args.seed
    )
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_size=0.10, stratify=y_train, random_state=args.seed
    )
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=args.seed)),
        ]
    )
    print(f"Training logistic regression: fit={len(y_fit)}, val={len(y_val)}, test={len(y_test)}")
    model.fit(x_fit, y_fit)
    p_val = model.predict_proba(x_val)[:, 1]
    p_test = model.predict_proba(x_test)[:, 1]

    temperature = TemperatureScaler().fit(y_val, p_val)
    adaptive = AdaptiveInfoCalibrator(use_uncertainty=True, use_semantic=True, adaptive=True).fit(
        y_val, p_val, texts=x_val, train_texts=x_fit, train_labels=y_fit
    )
    p_temperature = temperature.transform(p_test)
    p_adaptive = adaptive.transform(p_test, texts=x_test)
    metrics = {
        "uncalibrated": eval_probs(y_test, p_test),
        "temperature": eval_probs(y_test, p_temperature),
        "adaptive_historical_semantic": eval_probs(y_test, p_adaptive),
    }
    bootstrap = bootstrap_delta(
        y_test, p_temperature, p_adaptive, n_resamples=args.resamples, seed=args.seed + 1
    )
    payload = {
        "experiment": "E006-full-corpus-bootstrap",
        "purpose": "Power check of the historical entropy-plus-TF-IDF calibrator; no cross-model disagreement feature.",
        "data": str(args.data),
        "split": {"fit": len(y_fit), "validation": len(y_val), "test": len(y_test), "seed": args.seed},
        "model": "TF-IDF (30,000 features, 1-2 grams) plus class-balanced logistic regression",
        "metrics": metrics,
        "temperature": temperature.temperature,
        "adaptive_coefficients": adaptive.coef.tolist(),
        "paired_bootstrap": bootstrap,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.savez_compressed(
        args.out_dir / "heldout_predictions.npz",
        y_true=y_test,
        uncalibrated=p_test,
        temperature=p_temperature,
        adaptive_historical_semantic=p_adaptive,
    )
    print(json.dumps({"metrics": metrics, "bootstrap": {k: v for k, v in bootstrap.items() if k != "bootstrap_deltas"}}, indent=2))


if __name__ == "__main__":
    main()
