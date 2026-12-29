#!/usr/bin/env python3
"""E017: deletion faithfulness checks (logit margin + supporting-word ranking)."""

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
    predicted_class_logit_margin,
    predicted_class_prob_margin,
    predicted_confidence,
    project_roots,
    supporting_attribution,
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


def delete_unigrams(text: str, words: list[str]) -> str:
    out = text
    for w in words:
        if not w:
            continue
        out = re.sub(rf"\b{re.escape(w)}\b", " ", out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


def top_unigram_features(
    feat_names: np.ndarray,
    attr_row: np.ndarray,
    text: str,
    k: int,
    *,
    pred: int,
    ranking: str,
) -> list[str]:
    """Rank features by supporting (signed) or absolute attribution."""
    if ranking == "supporting":
        scores = supporting_attribution(attr_row, pred)
    else:
        scores = np.abs(attr_row)
    order = np.argsort(scores)[::-1]
    chosen = []
    text_l = text.lower()
    for j in order:
        f = str(feat_names[j])
        if " " in f:
            continue
        if f.lower() in text_l or re.search(rf"\b{re.escape(f)}\b", text, flags=re.IGNORECASE):
            chosen.append(f)
        if len(chosen) >= k:
            break
    return chosen


def top_words_from_list(words: list[str], attrs: np.ndarray, k: int, *, pred: int, ranking: str) -> list[str]:
    if ranking == "supporting":
        scores = supporting_attribution(attrs, pred)
    else:
        scores = np.abs(attrs)
    order = np.argsort(scores)[::-1]
    return [words[j] for j in order[:k] if j < len(words)]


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


def evaluate_deletions(
    *,
    indices: list[int],
    texts: list[str],
    predict_p,
    get_top_words,
    ranking: str,
    ks: list[int],
    fam: str,
    log: logging.Logger,
    done_rows: dict | None = None,
    on_row=None,
) -> tuple[list[dict], dict]:
    rows = []
    curve = {"k": [], "top_logit": [], "rand_logit": []}
    done_rows = done_rows or {}
    for k in ks:
        key = (fam, ranking, str(k))
        if key in done_rows:
            prev = done_rows[key]
            rows.append(prev)
            curve["k"].append(int(k))
            curve["top_logit"].append(float(prev.get("mean_drop_top", np.nan)))
            curve["rand_logit"].append(float(prev.get("mean_drop_random", np.nan)))
            log.info("%s ranking=%s k=%d reused from checkpoint", fam, ranking, k)
            if on_row is not None:
                on_row(prev)
            continue
        top_logit, rand_logit = [], []
        top_prob, rand_prob = [], []
        top_flips, rand_flips = [], []
        rng = np.random.default_rng(SEED_FAITHFULNESS + k + (0 if ranking == "supporting" else 50))
        for gi in indices:
            text = texts[gi]
            p0 = float(predict_p(text))
            pred0 = int(p0 >= 0.5)
            m0_logit = predicted_class_logit_margin(p0)
            m0_prob = predicted_class_prob_margin(p0)
            top_words = get_top_words(gi, text, pred0, k, ranking)
            text_top = delete_unigrams(text, top_words)
            p_top = float(predict_p(text_top))
            top_logit.append(m0_logit - predicted_class_logit_margin(p_top))
            top_prob.append(m0_prob - predicted_class_prob_margin(p_top))
            top_flips.append(int(int(p_top >= 0.5) != pred0))

            tokens = re.findall(r"\b\w+\b", text)
            rd_l, rd_p, rf = [], [], []
            for _ in range(10):
                if not tokens:
                    rd_l.append(0.0)
                    rd_p.append(0.0)
                    rf.append(0)
                    continue
                pick = list(rng.choice(tokens, size=min(k, len(tokens)), replace=False))
                text_r = delete_unigrams(text, pick)
                p_r = float(predict_p(text_r))
                rd_l.append(m0_logit - predicted_class_logit_margin(p_r))
                rd_p.append(m0_prob - predicted_class_prob_margin(p_r))
                rf.append(int(int(p_r >= 0.5) != pred0))
            rand_logit.append(float(np.mean(rd_l)))
            rand_prob.append(float(np.mean(rd_p)))
            rand_flips.append(float(np.mean(rf)))

        top_logit = np.asarray(top_logit, float)
        rand_logit = np.asarray(rand_logit, float)
        top_prob = np.asarray(top_prob, float)
        rand_prob = np.asarray(rand_prob, float)
        diff_l = top_logit - rand_logit
        diff_p = top_prob - rand_prob
        d_mean, d_lo, d_hi = bootstrap_mean_ci(diff_l, seed=SEED_FAITHFULNESS)
        p_mean, p_lo, p_hi = bootstrap_mean_ci(diff_p, seed=SEED_FAITHFULNESS + 7)
        rows.append(
            {
                "family": fam,
                "ranking": ranking,
                "k": k,
                "n": len(indices),
                "margin_unit": "logit",
                "mean_drop_top": float(np.mean(top_logit)),
                "mean_drop_random": float(np.mean(rand_logit)),
                "mean_diff_top_minus_random": d_mean,
                "diff_ci_low": d_lo,
                "diff_ci_high": d_hi,
                "faithful": bool(d_lo > 0),
                "mean_drop_top_prob": float(np.mean(top_prob)),
                "mean_drop_random_prob": float(np.mean(rand_prob)),
                "mean_diff_prob": p_mean,
                "diff_ci_low_prob": p_lo,
                "diff_ci_high_prob": p_hi,
                "pct_flip_top": float(100 * np.mean(top_flips)),
                "pct_flip_random": float(100 * np.mean(rand_flips)),
            }
        )
        curve["k"].append(k)
        curve["top_logit"].append(float(np.mean(top_logit)))
        curve["rand_logit"].append(float(np.mean(rand_logit)))
        log.info(
            "%s ranking=%s k=%d n=%d logit_diff=%.4f CI[%.4f,%.4f] faithful=%s",
            fam,
            ranking,
            k,
            len(indices),
            d_mean,
            d_lo,
            d_hi,
            d_lo > 0,
        )
        if on_row is not None:
            on_row(rows[-1])
    return rows, curve


def kflip_correlation(
    *,
    ids: list[int],
    texts: list[str],
    conf: np.ndarray,
    predict_p,
    get_top_words,
    fam: str,
    ranking: str = "supporting",
) -> dict | None:
    kflips, confs = [], []
    for gi in ids:
        text = texts[gi]
        p0 = float(predict_p(text))
        pred0 = int(p0 >= 0.5)
        order_feats = get_top_words(gi, text, pred0, 20, ranking)
        k_flip = 20
        for kk in range(1, 21):
            cur = delete_unigrams(text, order_feats[:kk])
            p = float(predict_p(cur))
            if int(p >= 0.5) != pred0:
                k_flip = kk
                break
        kflips.append(k_flip)
        confs.append(float(conf[gi]))
    if len(kflips) < 5:
        return None
    rho, pval = spearmanr(confs, kflips)
    return {
        "family": fam,
        "ranking": ranking,
        "k": "k_flip_corr",
        "n": len(kflips),
        "spearman_confidence_kflip": float(rho) if rho == rho else np.nan,
        "spearman_pvalue": float(pval) if pval == pval else np.nan,
        "median_k_flip": float(np.median(kflips)),
        "pct_censored_at_20": float(100 * np.mean(np.asarray(kflips) >= 20)),
    }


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
        rows: list[dict] = []
        done_rows: dict = {}
        partial_path = exp_dir / "table_XAI7_faithfulness.partial.csv"
        final_path = exp_dir / "table_XAI7_faithfulness.csv"
        seed_path = partial_path if partial_path.exists() else final_path
        if seed_path.exists():
            prev = pd.read_csv(seed_path)
            if "ranking" in prev.columns:
                for rec in prev.to_dict(orient="records"):
                    done_rows[(str(rec.get("family")), str(rec.get("ranking")), str(rec.get("k")))] = rec
                log.info("Loaded %d checkpoint rows from %s", len(done_rows), seed_path.name)

        def checkpoint_row(row: dict) -> None:
            key = (str(row["family"]), str(row.get("ranking")), str(row.get("k")))
            # Replace if reused, else append.
            replaced = False
            for i, existing in enumerate(rows):
                ek = (str(existing.get("family")), str(existing.get("ranking")), str(existing.get("k")))
                if ek == key:
                    rows[i] = row
                    replaced = True
                    break
            if not replaced:
                rows.append(row)
            done_rows[key] = row
            pd.DataFrame(rows).to_csv(partial_path, index=False)

        curve = {
            fam: {"k": [], "top_logit": [], "rand_logit": []}
            for fam in ["logistic_regression", "random_forest", "xgboost", "distilbert_matched"]
        }

        for fam in ["logistic_regression", "random_forest", "xgboost"]:
            attr_path = cache / f"attrs_{fam}.npz"
            if not attr_path.exists():
                log.warning("Missing %s — skip %s", attr_path, fam)
                continue
            if fam == "random_forest":
                blob = np.load(attr_path, allow_pickle=True)
                method = str(blob["method"][0]) if "method" in blob.files else "legacy"
                if method != "interventional_probability":
                    log.warning(
                        "RF attrs method=%s (not interventional_probability) — skip RF per A5",
                        method,
                    )
                    continue

            log.info("Faithfulness %s", fam)
            pipe = joblib.load(cache / f"pipeline_{fam}.joblib")
            data = np.load(attr_path, allow_pickle=True)
            indices = [int(i) for i in data["indices"]]
            attrs = data["attributions"]
            feat = data["feature_names"].astype(str)
            idx_map = {g: i for i, g in enumerate(indices)}
            s_rand = [i for i in sets["S_rand"][:300] if i in idx_map]
            log.info("%s deletion n=%d (target 300)", fam, len(s_rand))

            def predict_p(text: str, _pipe=pipe) -> float:
                return float(_pipe.predict_proba([text])[0, 1])

            def get_top_words(gi, text, pred, k, ranking, _feat=feat, _attrs=attrs, _map=idx_map):
                return top_unigram_features(_feat, _attrs[_map[gi]], text, k, pred=pred, ranking=ranking)

            for ranking in ("supporting", "absolute"):
                fam_rows, fam_curve = evaluate_deletions(
                    indices=s_rand,
                    texts=texts,
                    predict_p=predict_p,
                    get_top_words=get_top_words,
                    ranking=ranking,
                    ks=ks,
                    fam=fam,
                    log=log,
                    done_rows=done_rows,
                    on_row=checkpoint_row,
                )
                if ranking == "supporting":
                    curve[fam] = fam_curve

            p_temp = test[f"{fam}_temperature"].to_numpy()
            conf = predicted_confidence(p_temp)
            fam_sets = sets["families"][fam]
            ids = list(fam_sets["S_conf_ok"][:150]) + list(fam_sets["S_unc"][:150])
            ids = [i for i in ids if i in idx_map]
            kf_key = (fam, "supporting", "k_flip_corr")
            if kf_key in done_rows:
                checkpoint_row(done_rows[kf_key])
                log.info("%s k_flip_corr reused from checkpoint", fam)
            else:
                kf = kflip_correlation(
                    ids=ids,
                    texts=texts,
                    conf=conf,
                    predict_p=predict_p,
                    get_top_words=get_top_words,
                    fam=fam,
                    ranking="supporting",
                )
                if kf:
                    checkpoint_row(kf)

        # DistilBERT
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

            def predict_p_db(text: str) -> float:
                enc = tok(text, truncation=True, padding="max_length", max_length=256, return_tensors="pt")
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.no_grad():
                    logits = model(**enc).logits
                    p = torch.softmax(logits, dim=-1)[0, 1].item()
                return float(p)

            s_rand = [i for i in sets["S_rand"][:300] if i in word_recs]
            log.info("distilbert_matched deletion n=%d (target ≥300)", len(s_rand))

            def get_top_words_db(gi, text, pred, k, ranking, _recs=word_recs):
                rec = _recs[gi]
                return top_words_from_list(
                    rec["words"],
                    np.asarray(rec["attrs"], float),
                    k,
                    pred=pred,
                    ranking=ranking,
                )

            fam = "distilbert_matched"
            for ranking in ("supporting", "absolute"):
                fam_rows, fam_curve = evaluate_deletions(
                    indices=s_rand,
                    texts=texts,
                    predict_p=predict_p_db,
                    get_top_words=get_top_words_db,
                    ranking=ranking,
                    ks=ks,
                    fam=fam,
                    log=log,
                    done_rows=done_rows,
                    on_row=checkpoint_row,
                )
                if ranking == "supporting":
                    curve[fam] = fam_curve

            conf = predicted_confidence(test["distilbert_matched_temperature"].to_numpy())
            fam_sets = sets["families"][fam]
            ids = list(fam_sets["S_conf_ok"][:150]) + list(fam_sets["S_unc"][:150])
            ids = [i for i in ids if i in word_recs]
            kf_key = (fam, "supporting", "k_flip_corr")
            if kf_key in done_rows:
                checkpoint_row(done_rows[kf_key])
                log.info("%s k_flip_corr reused from checkpoint", fam)
            else:
                kf = kflip_correlation(
                    ids=ids,
                    texts=texts,
                    conf=conf,
                    predict_p=predict_p_db,
                    get_top_words=get_top_words_db,
                    fam=fam,
                    ranking="supporting",
                )
                if kf:
                    checkpoint_row(kf)
        else:
            log.warning("No DistilBERT word attrs yet — skip DistilBERT faithfulness")

        pd.DataFrame(rows).to_csv(exp_dir / "table_XAI7_faithfulness.csv", index=False)

        fig, axes = plt.subplots(2, 2, figsize=(9, 7))
        fams = ["logistic_regression", "random_forest", "xgboost", "distilbert_matched"]
        shorts = ["LR", "RF", "XGB", "DB"]
        for ax, fam, short in zip(axes.ravel(), fams, shorts):
            if not curve[fam]["k"]:
                ax.text(0.5, 0.5, "n/a", ha="center")
            else:
                ax.plot(curve[fam]["k"], curve[fam]["top_logit"], "o-", color="#4C78A8", label="top-k")
                ax.plot(curve[fam]["k"], curve[fam]["rand_logit"], "s--", color="#F58518", label="random")
                ax.legend(frameon=False, fontsize=8)
            ax.set_xlabel("k deleted")
            ax.set_ylabel("Mean logit-margin drop")
            ax.text(0.02, 1.02, short, transform=ax.transAxes, fontsize=10)
        fig.tight_layout()
        fig.savefig(exp_dir / "Fig_XAI6_deletion_curves.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        dump_json(
            exp_dir / "results.json",
            {
                "experiment": "E017-explanation-faithfulness",
                "primary_margin": "predicted-class logit margin (log-odds)",
                "secondary_margin": "probability |2p-1|",
                "primary_ranking": "supporting (signed toward predicted class)",
                "secondary_ranking": "absolute",
                "n_rows": len(rows),
            },
        )
        (exp_dir / "EXPERIMENT.md").write_text(
            """# E017 explanation faithfulness

## Purpose
Test whether deleting top-attributed tokens drops the predicted-class margin more than deleting random tokens.

## Protocol (v4 corrections A2/A3)
- Primary margin: predicted-class logit minus the other class (log-odds), from uncalibrated scores.
- Secondary margin: probability-space |2p-1| (reported in extra columns).
- Primary ranking: signed attribution toward the predicted class; delete top-k supporting unigrams.
- Secondary ranking: absolute attribution (extra rows with ranking=absolute).
- Up to 300 emails from S_rand with available attributions; n printed per row.
- Random control = 10 draws/email (seed 20260917).
- Faithful at k if logit mean(top−random) CI excludes 0 above zero.
- k_flip up to 20 on S_conf_ok ∪ S_unc; Spearman with calibrated confidence; report % censored at 20.
- RF included only when attrs were computed with interventional TreeSHAP (A5).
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
