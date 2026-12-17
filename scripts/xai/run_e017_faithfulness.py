#!/usr/bin/env python3
"""E017: deletion faithfulness checks for classical + DistilBERT attributions."""

from __future__ import annotations

import logging
import re
import sys
import traceback
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "src"))

from xai_utils import (  # noqa: E402
    SEED_FAITHFULNESS,
    dump_json,
    load_json,
    predicted_confidence,
    project_roots,
)


def setup_log(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("e017")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(path, mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def margin_from_proba(p: float) -> float:
    # predicted-class margin in probability space: |2p-1|
    return abs(2.0 * float(p) - 1.0)


def delete_unigrams(text: str, words: list[str]) -> str:
    out = text
    for w in words:
        if not w:
            continue
        out = re.sub(rf"\b{re.escape(w)}\b", " ", out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


def top_unigram_features(feat_names: np.ndarray, attr_row: np.ndarray, text: str, k: int) -> list[str]:
    order = np.argsort(np.abs(attr_row))[::-1]
    chosen = []
    text_l = text.lower()
    for j in order:
        f = str(feat_names[j])
        # unigrams only
        if " " in f:
            continue
        if f.lower() in text_l or re.search(rf"\b{re.escape(f)}\b", text, flags=re.IGNORECASE):
            chosen.append(f)
        if len(chosen) >= k:
            break
    return chosen


def bootstrap_mean_ci(x: np.ndarray, *, seed: int, n: int = 1000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = np.empty(n, float)
    for i in range(n):
        boots[i] = float(rng.choice(x, size=len(x), replace=True).mean())
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def main() -> int:
    roots = project_roots()
    exp_dir = roots["experiments"] / "E017-explanation-faithfulness"
    cache = roots["xai_cache"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = setup_log(exp_dir / "run.log")

    try:
        test = pd.read_parquet(cache / "test_context.parquet")
        sets = load_json(cache / "explain_sets.json")
        texts = test["text"].tolist()
        ks = [1, 3, 5, 10]
        rows = []
        curve = {fam: {"k": [], "top": [], "rand": []} for fam in ["logistic_regression", "random_forest", "xgboost", "distilbert_matched"]}

        # Classical
        for fam in ["logistic_regression", "random_forest", "xgboost"]:
            log.info("Faithfulness %s", fam)
            pipe = joblib.load(cache / f"pipeline_{fam}.joblib")
            data = np.load(cache / f"attrs_{fam}.npz", allow_pickle=True)
            indices = [int(i) for i in data["indices"]]
            attrs = data["attributions"]
            feat = data["feature_names"].astype(str)
            idx_map = {g: i for i, g in enumerate(indices)}
            s_rand = [i for i in sets["S_rand"][:300] if i in idx_map]
            if fam == "random_forest":
                s_rand = [i for i in sets["S_rand"][:300] if i in idx_map][:300]

            p_temp = test[f"{fam}_temperature"].to_numpy()
            conf = predicted_confidence(p_temp)

            for k in ks:
                top_drops = []
                rand_drops = []
                top_flips = []
                rand_flips = []
                rng = np.random.default_rng(SEED_FAITHFULNESS + k)
                for gi in s_rand:
                    text = texts[gi]
                    p0 = float(pipe.predict_proba([text])[0, 1])
                    pred0 = int(p0 >= 0.5)
                    m0 = margin_from_proba(p0)
                    top_words = top_unigram_features(feat, attrs[idx_map[gi]], text, k)
                    text_top = delete_unigrams(text, top_words)
                    p_top = float(pipe.predict_proba([text_top])[0, 1])
                    top_drops.append(m0 - margin_from_proba(p_top))
                    top_flips.append(int(int(p_top >= 0.5) != pred0))

                    # random control: 10 draws
                    tokens = re.findall(r"\b\w+\b", text)
                    rd = []
                    rf = []
                    for _ in range(10):
                        if not tokens:
                            rd.append(0.0)
                            rf.append(0)
                            continue
                        pick = list(rng.choice(tokens, size=min(k, len(tokens)), replace=False))
                        text_r = delete_unigrams(text, pick)
                        p_r = float(pipe.predict_proba([text_r])[0, 1])
                        rd.append(m0 - margin_from_proba(p_r))
                        rf.append(int(int(p_r >= 0.5) != pred0))
                    rand_drops.append(float(np.mean(rd)))
                    rand_flips.append(float(np.mean(rf)))

                top_drops = np.asarray(top_drops, float)
                rand_drops = np.asarray(rand_drops, float)
                diff = top_drops - rand_drops
                d_mean, d_lo, d_hi = bootstrap_mean_ci(diff, seed=SEED_FAITHFULNESS)
                rows.append(
                    {
                        "family": fam,
                        "k": k,
                        "mean_drop_top": float(np.mean(top_drops)),
                        "mean_drop_random": float(np.mean(rand_drops)),
                        "mean_diff_top_minus_random": d_mean,
                        "diff_ci_low": d_lo,
                        "diff_ci_high": d_hi,
                        "faithful": bool(d_lo > 0),
                        "pct_flip_top": float(100 * np.mean(top_flips)),
                        "pct_flip_random": float(100 * np.mean(rand_flips)),
                    }
                )
                curve[fam]["k"].append(k)
                curve[fam]["top"].append(float(np.mean(top_drops)))
                curve[fam]["rand"].append(float(np.mean(rand_drops)))

            # Metric 3: k_flip on S_conf_ok and S_unc
            fam_sets = sets["families"][fam]
            ids = list(fam_sets["S_conf_ok"][:150]) + list(fam_sets["S_unc"][:150])
            ids = [i for i in ids if i in idx_map]
            kflips = []
            confs = []
            for gi in ids:
                text = texts[gi]
                p0 = float(pipe.predict_proba([text])[0, 1])
                pred0 = int(p0 >= 0.5)
                order_feats = top_unigram_features(feat, attrs[idx_map[gi]], text, 20)
                k_flip = 20
                cur = text
                for kk in range(1, 21):
                    if kk <= len(order_feats):
                        cur = delete_unigrams(text, order_feats[:kk])
                    p = float(pipe.predict_proba([cur])[0, 1])
                    if int(p >= 0.5) != pred0:
                        k_flip = kk
                        break
                kflips.append(k_flip)
                confs.append(float(conf[gi]))
            if len(kflips) >= 5:
                rho, pval = spearmanr(confs, kflips)
                rows.append(
                    {
                        "family": fam,
                        "k": "k_flip_corr",
                        "spearman_confidence_kflip": float(rho) if rho == rho else np.nan,
                        "spearman_pvalue": float(pval) if pval == pval else np.nan,
                        "n": len(kflips),
                        "median_k_flip": float(np.median(kflips)),
                    }
                )

        # DistilBERT if attrs exist
        db_words = cache / "attrs_distilbert_matched_words.json"
        if db_words.exists():
            log.info("Faithfulness distilbert_matched")
            word_recs = {int(r["test_idx"]): r for r in load_json(db_words)}
            ckpt = roots["experiments"] / "E010-distilbert-full-corpus" / "checkpoints" / "distilbert-e006-fit"
            tok = AutoTokenizer.from_pretrained(str(ckpt))
            model = AutoModelForSequenceClassification.from_pretrained(str(ckpt))
            model.eval()
            device = torch.device("cpu")
            model.to(device)

            def predict_p(text: str) -> float:
                enc = tok(text, truncation=True, padding="max_length", max_length=256, return_tensors="pt")
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.no_grad():
                    logits = model(**enc).logits
                    p = torch.softmax(logits, dim=-1)[0, 1].item()
                return float(p)

            s_rand = [i for i in sets["S_rand"][:300] if i in word_recs]
            fam = "distilbert_matched"
            for k in ks:
                top_drops, rand_drops, top_flips, rand_flips = [], [], [], []
                rng = np.random.default_rng(SEED_FAITHFULNESS + 100 + k)
                for gi in s_rand:
                    text = texts[gi]
                    rec = word_recs[gi]
                    words = rec["words"]
                    attrs = np.asarray(rec["attrs"], float)
                    p0 = predict_p(text)
                    pred0 = int(p0 >= 0.5)
                    m0 = margin_from_proba(p0)
                    order = np.argsort(np.abs(attrs))[::-1]
                    top_w = [words[j] for j in order[:k] if j < len(words)]
                    text_top = delete_unigrams(text, top_w)
                    p_top = predict_p(text_top)
                    top_drops.append(m0 - margin_from_proba(p_top))
                    top_flips.append(int(int(p_top >= 0.5) != pred0))
                    rd, rf = [], []
                    for _ in range(10):
                        if not words:
                            rd.append(0.0); rf.append(0); continue
                        pick = list(rng.choice(words, size=min(k, len(words)), replace=False))
                        text_r = delete_unigrams(text, pick)
                        p_r = predict_p(text_r)
                        rd.append(m0 - margin_from_proba(p_r))
                        rf.append(int(int(p_r >= 0.5) != pred0))
                    rand_drops.append(float(np.mean(rd)))
                    rand_flips.append(float(np.mean(rf)))
                top_drops = np.asarray(top_drops, float)
                rand_drops = np.asarray(rand_drops, float)
                diff = top_drops - rand_drops
                d_mean, d_lo, d_hi = bootstrap_mean_ci(diff, seed=SEED_FAITHFULNESS)
                rows.append(
                    {
                        "family": fam,
                        "k": k,
                        "mean_drop_top": float(np.mean(top_drops)),
                        "mean_drop_random": float(np.mean(rand_drops)),
                        "mean_diff_top_minus_random": d_mean,
                        "diff_ci_low": d_lo,
                        "diff_ci_high": d_hi,
                        "faithful": bool(d_lo > 0),
                        "pct_flip_top": float(100 * np.mean(top_flips)),
                        "pct_flip_random": float(100 * np.mean(rand_flips)),
                    }
                )
                curve[fam]["k"].append(k)
                curve[fam]["top"].append(float(np.mean(top_drops)))
                curve[fam]["rand"].append(float(np.mean(rand_drops)))

        pd.DataFrame(rows).to_csv(exp_dir / "table_XAI7_faithfulness.csv", index=False)

        fig, axes = plt.subplots(2, 2, figsize=(9, 7))
        fams = ["logistic_regression", "random_forest", "xgboost", "distilbert_matched"]
        shorts = ["LR", "RF", "XGB", "DB"]
        for ax, fam, short in zip(axes.ravel(), fams, shorts):
            if not curve[fam]["k"]:
                ax.text(0.5, 0.5, "n/a", ha="center")
            else:
                ax.plot(curve[fam]["k"], curve[fam]["top"], "o-", color="#4C78A8", label="top-k")
                ax.plot(curve[fam]["k"], curve[fam]["rand"], "s--", color="#F58518", label="random")
                ax.legend(frameon=False, fontsize=8)
            ax.set_xlabel("k deleted")
            ax.set_ylabel("Mean margin drop")
            ax.text(0.02, 1.02, short, transform=ax.transAxes, fontsize=10)
        fig.tight_layout()
        fig.savefig(exp_dir / "Fig_XAI6_deletion_curves.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        dump_json(exp_dir / "results.json", {"experiment": "E017-explanation-faithfulness", "n_rows": len(rows)})
        (exp_dir / "EXPERIMENT.md").write_text(
            """# E017 explanation faithfulness

## Purpose
Test whether deleting top-attributed tokens drops the predicted-class margin more than deleting random tokens.

## Protocol
- 300 emails from S_rand (available attributed indices).
- k in {1,3,5,10}; random control = 10 draws/email (seed 20260917).
- Faithful at k if mean(top−random) CI excludes 0 above zero.
- k_flip up to 20 on S_conf_ok ∪ S_unc; Spearman with calibrated confidence.
""",
            encoding="utf-8",
        )
        log.info("E017 complete")
        return 0
    except Exception as exc:
        log.error("E017 failed: %s\n%s", exc, traceback.format_exc())
        dump_json(exp_dir / "results.json", {"status": "FAIL", "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
