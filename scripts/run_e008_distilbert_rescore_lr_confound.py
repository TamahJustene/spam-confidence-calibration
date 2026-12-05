#!/usr/bin/env python3
"""E008: DistilBERT large held-out rescore + LR train-size confound (Day 3).

1) Score the existing E002 DistilBERT checkpoint on the E006 split (no retrain).
2) Fit LR on 6,400 rows drawn from the E006 fit partition vs the full 28,771-row
   fit, both evaluated on the same 7,993-row test set, to isolate train-size vs
   test-size effects on uncalibrated ECE.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calibration import AdaptiveInfoCalibrator, TemperatureScaler
from metrics import ece_binary, eval_probs

APPLY_ROOT = Path(__file__).resolve().parents[7]
DEFAULT_DATA = APPLY_ROOT / "_shared" / "datasets" / "phishing-phase1" / "unified.parquet"
EXP_DIR = Path(__file__).resolve().parents[3] / "06_experiments" / "E008-distilbert-rescore-lr-confound"
E002_CKPT = (
    Path(__file__).resolve().parents[3]
    / "06_experiments"
    / "E002-distilbert-baseline"
    / "checkpoints"
    / "distilbert-smoke"
)
E006_SEED = 20260913


class EmailDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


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
    return {
        "observed": float(ece_binary(y_true, prob)),
        "n_resamples": n_resamples,
        "seed": seed,
        "percentile_95_ci": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
    }


@torch.no_grad()
def predict_proba(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for batch in loader:
        labels.append(batch["labels"].numpy())
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        p = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
        probs.append(p)
    return np.concatenate(probs), np.concatenate(labels)


def calibrate_and_eval(y_val, p_val, y_test, p_test, x_val, x_test, x_fit, y_fit, *, resamples, seed):
    temperature = TemperatureScaler().fit(y_val, p_val)
    adaptive = AdaptiveInfoCalibrator(use_uncertainty=True, use_semantic=True, adaptive=True).fit(
        y_val, p_val, texts=x_val, train_texts=x_fit, train_labels=y_fit
    )
    p_temp = temperature.transform(p_test)
    p_adapt = adaptive.transform(p_test, texts=x_test)
    return {
        "metrics": {
            "uncalibrated": eval_probs(y_test, p_test),
            "temperature": eval_probs(y_test, p_temp),
            "adaptive_historical_semantic": eval_probs(y_test, p_adapt),
        },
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


def run_distilbert(x_fit, x_val, x_test, y_fit, y_val, y_test, *, ckpt: Path, max_length: int, batch_size: int, resamples: int, seed: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[distilbert] device={device} ckpt={ckpt}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
    model = AutoModelForSequenceClassification.from_pretrained(str(ckpt))
    model.to(device)
    val_loader = DataLoader(
        EmailDataset(x_val, y_val.tolist(), tokenizer, max_length), batch_size=batch_size
    )
    test_loader = DataLoader(
        EmailDataset(x_test, y_test.tolist(), tokenizer, max_length), batch_size=batch_size
    )
    p_val, y_val_chk = predict_proba(model, val_loader, device)
    p_test, y_test_chk = predict_proba(model, test_loader, device)
    assert np.array_equal(y_val_chk, y_val)
    assert np.array_equal(y_test_chk, y_test)
    # Semantic calibrator needs train texts; use fit texts from the E006 split
    # (not DistilBERT's original smoke train) for the adaptive features only.
    out = calibrate_and_eval(
        y_val, p_val, y_test, p_test, x_val, x_test, x_fit, y_fit, resamples=resamples, seed=seed
    )
    out["note"] = (
        "DistilBERT checkpoint is the E002 smoke fine-tune (seed 42, n=4000). "
        "Scored on the E006 full-corpus held-out split (seed 20260913) without retraining. "
        "Some smoke-train rows may overlap the new test set; discrimination numbers are "
        "therefore secondary to calibration bootstrap on this large slice."
    )
    return out


def sample_fit_subset(x_fit, y_fit, n: int, seed: int):
    y_fit = np.asarray(y_fit)
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_fit == 1)[0]
    neg_idx = np.where(y_fit == 0)[0]
    n_pos = min(len(pos_idx), n // 2)
    n_neg = min(len(neg_idx), n - n_pos)
    chosen = np.concatenate(
        [
            rng.choice(pos_idx, size=n_pos, replace=False),
            rng.choice(neg_idx, size=n_neg, replace=False),
        ]
    )
    rng.shuffle(chosen)
    return [x_fit[i] for i in chosen], y_fit[chosen]


def run_lr_confound(x_fit, x_val, x_test, y_fit, y_val, y_test, *, small_n: int, resamples: int, seed: int):
    """Both LRs evaluated on the same E006 val/test; small fit drawn from fit partition only."""
    x_small, y_small = sample_fit_subset(x_fit, y_fit, small_n, seed=seed + 17)
    print(f"[lr_confound] small_fit={len(y_small)} full_fit={len(y_fit)} test={len(y_test)}", flush=True)

    def fit_lr(x, y):
        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
            ]
        )
        pipe.fit(x, y)
        return pipe

    lr_small = fit_lr(x_small, y_small)
    lr_full = fit_lr(x_fit, y_fit)

    # Uncalibrated ECE on the shared test set (primary confound comparison)
    p_small_test = lr_small.predict_proba(x_test)[:, 1]
    p_full_test = lr_full.predict_proba(x_test)[:, 1]
    p_small_val = lr_small.predict_proba(x_val)[:, 1]
    p_full_val = lr_full.predict_proba(x_val)[:, 1]

    small_pack = calibrate_and_eval(
        y_val, p_small_val, y_test, p_small_test, x_val, x_test, x_small, y_small,
        resamples=resamples, seed=seed + 50,
    )
    full_pack = calibrate_and_eval(
        y_val, p_full_val, y_test, p_full_test, x_val, x_test, x_fit, y_fit,
        resamples=resamples, seed=seed + 60,
    )

    # Bootstrap CI for uncalibrated ECE difference (full - small) on same test
    rng = np.random.default_rng(seed + 70)
    n = len(y_test)
    deltas = np.empty(resamples, dtype=float)
    for i in range(resamples):
        idx = rng.integers(0, n, size=n)
        deltas[i] = ece_binary(y_test[idx], p_full_test[idx]) - ece_binary(
            y_test[idx], p_small_test[idx]
        )
    observed = ece_binary(y_test, p_full_test) - ece_binary(y_test, p_small_test)

    return {
        "design": {
            "shared_test_n": len(y_test),
            "shared_val_n": len(y_val),
            "small_fit_n": len(y_small),
            "full_fit_n": len(y_fit),
            "small_fit_source": "stratified sample drawn only from E006 fit partition (no test leakage)",
            "interpretation": (
                "Same test and validation partitions. Difference in uncalibrated ECE isolates "
                "classifier train-size effects from held-out test-size / ECE estimation effects."
            ),
        },
        "fit_6400_from_e006_fit": {
            k: v for k, v in small_pack.items() if k != "predictions"
        },
        "fit_28771_e006": {k: v for k, v in full_pack.items() if k != "predictions"},
        "uncalibrated_ece_full_minus_small": {
            "observed_delta": float(observed),
            "percentile_95_ci": [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))],
            "n_resamples": resamples,
        },
        "predictions_small": small_pack["predictions"],
        "predictions_full": full_pack["predictions"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--seed", type=int, default=E006_SEED)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--ckpt", type=Path, default=E002_CKPT)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--small-fit-n", type=int, default=6400)
    parser.add_argument("--skip-distilbert", action="store_true")
    parser.add_argument("--skip-lr-confound", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=EXP_DIR)
    args = parser.parse_args()

    df = pd.read_parquet(args.data).dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.slice(0, 8000)
    df["label"] = df["label"].astype(int)
    x_fit, x_val, x_test, y_fit, y_val, y_test = make_split(df, args.seed)
    assert len(y_fit) == 28771 and len(y_val) == 3197 and len(y_test) == 7993

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "E008-distilbert-rescore-lr-confound",
        "data": str(args.data),
        "split": {"fit": len(y_fit), "validation": len(y_val), "test": len(y_test), "seed": args.seed},
    }

    if not args.skip_distilbert:
        db = run_distilbert(
            x_fit, x_val, x_test, y_fit, y_val, y_test,
            ckpt=args.ckpt, max_length=args.max_length, batch_size=args.batch_size,
            resamples=args.resamples, seed=args.seed,
        )
        preds = db.pop("predictions")
        np.savez_compressed(args.out_dir / "heldout_predictions_distilbert.npz", **preds)
        payload["distilbert"] = db
        print(json.dumps({"distilbert_ece": {k: db["metrics"][k]["ece"] for k in db["metrics"]}}, indent=2), flush=True)

    if not args.skip_lr_confound:
        confound = run_lr_confound(
            x_fit, x_val, x_test, y_fit, y_val, y_test,
            small_n=args.small_fit_n, resamples=args.resamples, seed=args.seed,
        )
        np.savez_compressed(
            args.out_dir / "heldout_predictions_lr_fit6400.npz", **confound.pop("predictions_small")
        )
        np.savez_compressed(
            args.out_dir / "heldout_predictions_lr_fit28771.npz", **confound.pop("predictions_full")
        )
        payload["lr_train_size_confound"] = confound
        print(
            json.dumps(
                {
                    "uncal_ece_6400": confound["fit_6400_from_e006_fit"]["metrics"]["uncalibrated"]["ece"],
                    "uncal_ece_28771": confound["fit_28771_e006"]["metrics"]["uncalibrated"]["ece"],
                    "delta_full_minus_small": confound["uncalibrated_ece_full_minus_small"],
                },
                indent=2,
            ),
            flush=True,
        )

    (args.out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
