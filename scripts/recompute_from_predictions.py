#!/usr/bin/env python3
"""Recompute ECE and adaptive-minus-Temperature bootstrap CIs from deposited predictions.

Does not require the raw email corpus. Uses the held-out prediction archives under
predictions/ and the same ECE / bootstrap definitions as the paper.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics import ece_binary  # noqa: E402


PRED = ROOT / "predictions"
N_RESAMPLES = 1000
SEED = 20260913


def bootstrap_delta(
    y_true: np.ndarray,
    temp_prob: np.ndarray,
    adaptive_prob: np.ndarray,
    *,
    n_resamples: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        d = ece_binary(y_true[idx], adaptive_prob[idx]) - ece_binary(
            y_true[idx], temp_prob[idx]
        )
        deltas[i] = float(d)
    point = float(ece_binary(y_true, adaptive_prob) - ece_binary(y_true, temp_prob))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta": point,
        "ci95": [float(lo), float(hi)],
        "n_resamples": n_resamples,
    }


def load_npz(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    return {k: data[k] for k in data.files}


def summarize_family(name: str, path: Path) -> dict:
    d = load_npz(path)
    # Expected keys vary slightly across archives; normalize.
    y = d.get("y_true", d.get("labels", d.get("y")))
    uncal = d.get("uncalibrated", d.get("p_uncal", d.get("uncal_prob")))
    temp = d.get("temperature", d.get("p_temp", d.get("temp_prob")))
    adapt = d.get(
        "adaptive_historical_semantic",
        d.get("p_adaptive", d.get("adaptive_prob")),
    )
    if y is None or temp is None or adapt is None:
        return {"family": name, "file": path.name, "keys": sorted(d.keys()), "error": "missing keys"}
    out = {
        "family": name,
        "file": path.name,
        "n": int(len(y)),
        "uncal_ece": float(ece_binary(y, uncal)) if uncal is not None else None,
        "temp_ece": float(ece_binary(y, temp)),
        "adaptive_ece": float(ece_binary(y, adapt)),
    }
    out.update(bootstrap_delta(y, temp, adapt, n_resamples=N_RESAMPLES, seed=SEED))
    return out


def main() -> None:
    mapping = {
        "logistic_regression_fit28771": PRED / "heldout_predictions_lr_fit28771.npz",
        "logistic_regression_fit6400": PRED / "heldout_predictions_lr_fit6400.npz",
        "random_forest": PRED / "heldout_predictions_random_forest.npz",
        "xgboost": PRED / "heldout_predictions_xgboost.npz",
        "distilbert_matched": PRED / "heldout_predictions_distilbert_matched.npz",
        "distilbert_smoke": PRED / "heldout_predictions_distilbert_smoke.npz",
    }
    rows = []
    for name, path in mapping.items():
        if not path.exists():
            rows.append({"family": name, "error": f"missing {path.name}"})
            continue
        rows.append(summarize_family(name, path))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
