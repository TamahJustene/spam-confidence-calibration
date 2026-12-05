#!/usr/bin/env python3
"""E007: full-corpus RF / XGBoost under the identical E006 protocol.

Same Phase-1 corpus, same seed, same fit/val/test sizes, same Temperature vs
historical adaptive calibrators, same 1,000 paired bootstrap resamples.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:
    HAS_XGB = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calibration import AdaptiveInfoCalibrator, TemperatureScaler
from metrics import ece_binary, eval_probs

APPLY_ROOT = Path(__file__).resolve().parents[7]
DEFAULT_DATA = APPLY_ROOT / "_shared" / "datasets" / "phishing-phase1" / "unified.parquet"
EXP_DIR = Path(__file__).resolve().parents[3] / "06_experiments" / "E007-cross-family-full-corpus"
E006_SEED = 20260913


def make_split(df: pd.DataFrame, seed: int):
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"].tolist(),
        df["label"].to_numpy(),
        test_size=0.20,
        stratify=df["label"],
        random_state=seed,
    )
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_size=0.10, stratify=y_train, random_state=seed
    )
    return x_fit, x_val, x_test, y_fit, y_val, y_test


def bootstrap_delta(y_true, temp_prob, adaptive_prob, *, n_resamples: int, seed: int) -> dict:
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
    }


def bootstrap_ece(y_true, prob, *, n_resamples: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        index = rng.integers(0, n, size=n)
        values[i] = ece_binary(y_true[index], prob[index])
    observed = ece_binary(y_true, prob)
    return {
        "observed": float(observed),
        "n_resamples": n_resamples,
        "seed": seed,
        "percentile_95_ci": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
    }


def build_models(seed: int) -> dict:
    models = {
        "random_forest": Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=seed,
                        n_jobs=-1,
                        class_weight="balanced_subsample",
                    ),
                ),
            ]
        ),
    }
    if HAS_XGB:
        models["xgboost"] = Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=6,
                        learning_rate=0.1,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        eval_metric="logloss",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    return models


def run_one(name: str, model, x_fit, x_val, x_test, y_fit, y_val, y_test, *, resamples: int, seed: int) -> dict:
    print(f"[{name}] fit={len(y_fit)} val={len(y_val)} test={len(y_test)}", flush=True)
    model.fit(x_fit, y_fit)
    p_val = model.predict_proba(x_val)[:, 1]
    p_test = model.predict_proba(x_test)[:, 1]
    temperature = TemperatureScaler().fit(y_val, p_val)
    adaptive = AdaptiveInfoCalibrator(use_uncertainty=True, use_semantic=True, adaptive=True).fit(
        y_val, p_val, texts=x_val, train_texts=x_fit, train_labels=y_fit
    )
    p_temp = temperature.transform(p_test)
    p_adapt = adaptive.transform(p_test, texts=x_test)
    metrics = {
        "uncalibrated": eval_probs(y_test, p_test),
        "temperature": eval_probs(y_test, p_temp),
        "adaptive_historical_semantic": eval_probs(y_test, p_adapt),
    }
    return {
        "model": name,
        "metrics": metrics,
        "temperature": temperature.temperature,
        "adaptive_coefficients": adaptive.coef.tolist(),
        "paired_bootstrap_adaptive_minus_temperature": bootstrap_delta(
            y_test, p_temp, p_adapt, n_resamples=resamples, seed=seed + 1
        ),
        "bootstrap_ece": {
            "uncalibrated": bootstrap_ece(y_test, p_test, n_resamples=resamples, seed=seed + 2),
            "temperature": bootstrap_ece(y_test, p_temp, n_resamples=resamples, seed=seed + 3),
            "adaptive_historical_semantic": bootstrap_ece(
                y_test, p_adapt, n_resamples=resamples, seed=seed + 4
            ),
        },
        "predictions": {
            "y_true": y_test,
            "uncalibrated": p_test,
            "temperature": p_temp,
            "adaptive_historical_semantic": p_adapt,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--seed", type=int, default=E006_SEED)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--models", nargs="+", default=["random_forest", "xgboost"])
    parser.add_argument("--out-dir", type=Path, default=EXP_DIR)
    args = parser.parse_args()

    if "xgboost" in args.models and not HAS_XGB:
        raise SystemExit("XGBoost requested but xgboost is not installed")

    df = pd.read_parquet(args.data).dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.slice(0, 8000)
    df["label"] = df["label"].astype(int)
    x_fit, x_val, x_test, y_fit, y_val, y_test = make_split(df, args.seed)
    assert len(y_fit) == 28771 and len(y_val) == 3197 and len(y_test) == 7993, (
        f"Unexpected split sizes: {len(y_fit)}/{len(y_val)}/{len(y_test)}"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "split_sizes.npz",
        fit=np.array([len(y_fit)]),
        val=np.array([len(y_val)]),
        test=np.array([len(y_test)]),
        seed=np.array([args.seed]),
    )

    available = build_models(args.seed)
    results = {
        "experiment": "E007-cross-family-full-corpus",
        "purpose": "E006 protocol for RF and XGBoost to power the Track B cross-family claim.",
        "data": str(args.data),
        "split": {"fit": len(y_fit), "validation": len(y_val), "test": len(y_test), "seed": args.seed},
        "models": {},
    }
    for name in args.models:
        if name not in available:
            raise SystemExit(f"Unknown model {name}; choose from {list(available)}")
        out = run_one(
            name,
            available[name],
            x_fit,
            x_val,
            x_test,
            y_fit,
            y_val,
            y_test,
            resamples=args.resamples,
            seed=args.seed,
        )
        preds = out.pop("predictions")
        np.savez_compressed(args.out_dir / f"heldout_predictions_{name}.npz", **preds)
        results["models"][name] = out
        summary = {
            k: {m: out["metrics"][k][m] for m in ("f1", "pr_auc", "mcc", "roc_auc", "ece")}
            for k in out["metrics"]
        }
        print(json.dumps({name: summary}, indent=2), flush=True)

    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
