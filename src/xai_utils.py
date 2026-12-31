"""Shared helpers for Paper 2 XAI experiments (E011–E018).

Locked calibration / metrics code stays in calibration.py and metrics.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SEED_SPLIT = 20260913
SEED_BOOTSTRAP_XAI = 20260915
SEED_EXPLAIN_SETS = 20260914
SEED_RESIDUAL_CV = 20260916
SEED_FAITHFULNESS = 20260917

FAMILIES = ("logistic_regression", "random_forest", "xgboost", "distilbert_matched")


def project_roots() -> dict[str, Path]:
    """Resolve code, experiment, and apply roots from this file location."""
    code_root = Path(__file__).resolve().parents[1]  # phishing-calibration/
    project_root = Path(__file__).resolve().parents[3]  # P02-...
    apply_root = Path(__file__).resolve().parents[7]  # Apply /
    return {
        "code": code_root,
        "project": project_root,
        "apply": apply_root,
        "experiments": project_root / "06_experiments",
        "xai_cache": code_root / "xai_cache",
        "data": apply_root / "_shared" / "datasets" / "phishing-phase1" / "unified.parquet",
    }


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _json_default(obj: Any):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def preprocess_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Match locked E006/E007/E010 preprocessing."""
    out = df.dropna(subset=["text", "label"]).copy()
    out["text"] = out["text"].astype(str).str.slice(0, 8000)
    out["label"] = out["label"].astype(int)
    return out


def index_aligned_split(df: pd.DataFrame, seed: int = SEED_SPLIT):
    """Same stratification as run_e007.make_split, but keeps row indices for metadata."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(df))
    i_train, i_test = train_test_split(
        idx,
        test_size=0.20,
        stratify=df["label"].to_numpy(),
        random_state=seed,
    )
    i_fit, i_val = train_test_split(
        i_train,
        test_size=0.10,
        stratify=df["label"].to_numpy()[i_train],
        random_state=seed,
    )
    return i_fit, i_val, i_test


def clip_probs(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def predicted_confidence(p: np.ndarray) -> np.ndarray:
    p = clip_probs(p)
    return np.maximum(p, 1.0 - p)


def logit(p: np.ndarray | float) -> np.ndarray | float:
    p = clip_probs(np.asarray(p, dtype=float))
    return np.log(p / (1.0 - p))


PROB_CLIP_EPS = 1e-6


def predicted_class_logit_margin(p: float, pred: int | None = None) -> float:
    """Margin of class `pred` (log-odds). If pred is None, use the class predicted from p.

    Probabilities are clipped to [1e-6, 1-1e-6] before the logit, including random-forest
    probabilities that can be exactly 0 or 1.
    """
    p = float(clip_probs(np.asarray([p]), PROB_CLIP_EPS)[0])
    if pred is None:
        pred = 1 if p >= 0.5 else 0
    z = float(logit(p))
    return z if int(pred) == 1 else -z


def predicted_class_prob_margin(p: float, pred: int | None = None) -> float:
    """Secondary probability margin. With pred set, it is the probability of that class minus the other."""
    p = float(p)
    if pred is None:
        return abs(2.0 * p - 1.0)
    return (2.0 * p - 1.0) if int(pred) == 1 else (1.0 - 2.0 * p)


def supporting_attribution(attr: np.ndarray, pred: int) -> np.ndarray:
    """Signed attribution toward the predicted class (+spam / -ham)."""
    sign = 1.0 if int(pred) == 1 else -1.0
    return np.asarray(attr, dtype=float) * sign


def attribution_concentration(attr: np.ndarray, k: int) -> float:
    a = np.abs(np.asarray(attr, dtype=float).ravel())
    total = float(a.sum())
    if total <= 0:
        return float("nan")
    top = np.sort(a)[::-1][:k]
    return float(top.sum() / total)


def attribution_entropy(attr: np.ndarray) -> float:
    """Normalised entropy of absolute attributions in [0, 1]."""
    a = np.abs(np.asarray(attr, dtype=float).ravel())
    total = float(a.sum())
    if total <= 0:
        return float("nan")
    p = a / total
    p = p[p > 0]
    h = float(-(p * np.log(p)).sum())
    h_max = float(np.log(len(p))) if len(p) > 1 else 1.0
    return float(h / h_max) if h_max > 0 else 0.0


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    # Efficient pairwise via broadcasting for modest sizes
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def bootstrap_ci_mean_diff(x: np.ndarray, y: np.ndarray, *, n: int = 1000, seed: int = SEED_BOOTSTRAP_XAI):
    """Bootstrap CI for mean(x)-mean(y) using paired resampling of each sample separately via mean difference of medians-style: resample each group."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if len(x) == 0 or len(y) == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(np.mean(x) - np.mean(y))
    rng = np.random.default_rng(seed)
    boots = np.empty(n, dtype=float)
    for i in range(n):
        xb = rng.choice(x, size=len(x), replace=True)
        yb = rng.choice(y, size=len(y), replace=True)
        boots[i] = float(xb.mean() - yb.mean())
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, float(lo), float(hi)


def map_source3(raw: str) -> str:
    s = str(raw)
    if s in ("Assassin", "SpamAssassin"):
        return "SpamAssassin"
    if s == "Ling":
        return "Ling-Spam"
    return s
