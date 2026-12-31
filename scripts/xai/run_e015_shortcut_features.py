#!/usr/bin/env python3
"""E015: source-specific shortcut features and top-feature audit."""

from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "src"))

from xai_utils import (  # noqa: E402
    dump_json,
    index_aligned_split,
    load_json,
    map_source3,
    predicted_confidence,
    preprocess_corpus,
    project_roots,
)


def setup_log(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("e015")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(path, mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


AUDIT_LABELS_PATH = Path(__file__).resolve().parent / "audit_labels.csv"
AUDIT_CATEGORIES = [
    "content_word",
    "header_or_formatting",
    "named_entity",
    "url_or_domain",
    "date_or_temporal_artefact",
    "other",
    "unsure",
]
LABEL_SOURCE = "author_reviewed"


def load_audit_labels() -> dict:
    table = pd.read_csv(AUDIT_LABELS_PATH, dtype=str, keep_default_na=False)
    bad = set(table["audit_label"]) - set(AUDIT_CATEGORIES)
    if bad:
        raise ValueError(f"Unknown audit labels: {sorted(bad)}")
    return {r.feature.lower(): (r.audit_label, r.rationale) for r in table.itertuples(index=False)}


def audit_fields(feat: str, labels: dict) -> dict:
    if feat.lower() in labels:
        label, why = labels[feat.lower()]
        return {"audit_label": label, "rationale": why, "label_source": LABEL_SOURCE}
    return {"audit_label": "unsure", "rationale": "not yet labelled", "label_source": "unlabelled"}


def db_mass_share(recs: dict, ids, source_specific: dict) -> float:
    shares = []
    for gi in ids:
        rec = recs.get(int(gi))
        if rec is None:
            continue
        a = np.abs(np.asarray(rec["attrs"], float))
        tot = float(a.sum())
        if tot <= 0:
            continue
        mask = np.array([w.lower() in source_specific for w in rec["words"]], dtype=bool)
        shares.append(float(a[mask].sum() / tot))
    return float(np.mean(shares)) if shares else float("nan")


def is_source_specific_feature(feat: str, source_specific: dict) -> bool:
    if feat in source_specific:
        return True
    return any(p in source_specific for p in feat.split())


def mass_shares_on_mask(attrs: np.ndarray, idx_map: dict, id_list, mask: np.ndarray) -> np.ndarray:
    shares = []
    for gi in id_list:
        gi = int(gi)
        if gi not in idx_map:
            continue
        a = np.abs(attrs[idx_map[gi]])
        tot = float(a.sum())
        if tot <= 0:
            continue
        shares.append(float(a[mask].sum() / tot))
    return np.asarray(shares, dtype=float)


def mass_share_on_mask(attrs: np.ndarray, indices: list[int], idx_map: dict, id_list, mask: np.ndarray) -> float:
    shares = mass_shares_on_mask(attrs, idx_map, id_list, mask)
    return float(np.mean(shares)) if len(shares) else float("nan")


def bootstrap_mean_ci(x: np.ndarray, seed: int = 20260915) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.empty(1000, dtype=float)
    for i in range(1000):
        boots[i] = float(rng.choice(x, size=len(x), replace=True).mean())
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def bootstrap_diff_ci(err: np.ndarray, ok: np.ndarray, seed: int = 20260915) -> tuple[float, float, float]:
    err = np.asarray(err, dtype=float)
    ok = np.asarray(ok, dtype=float)
    err = err[np.isfinite(err)]
    ok = ok[np.isfinite(ok)]
    if len(err) == 0 or len(ok) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.empty(1000, dtype=float)
    for i in range(1000):
        boots[i] = float(rng.choice(err, size=len(err), replace=True).mean() - rng.choice(ok, size=len(ok), replace=True).mean())
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(err.mean() - ok.mean()), float(lo), float(hi)


def main() -> int:
    roots = project_roots()
    exp_dir = roots["experiments"] / "E015-shortcut-features"
    cache = roots["xai_cache"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = setup_log(exp_dir / "run.log")

    try:
        df = preprocess_corpus(pd.read_parquet(roots["data"]))
        raw_counts = df["dataset_name"].value_counts().to_dict()
        df["source3"] = df["dataset_name"].map(map_source3)
        merged_counts = df["source3"].value_counts()
        corpus_rows = []
        for src, n in merged_counts.items():
            corpus_rows.append(
                {
                    "source": str(src),
                    "n": int(n),
                    "pct": float(100.0 * n / len(df)),
                    "note": "Assassin+SpamAssassin merged" if src == "SpamAssassin" else "",
                }
            )
        corpus_rows.append(
            {
                "source": "RAW_LABELS",
                "n": int(len(df)),
                "pct": 100.0,
                "note": str(raw_counts),
            }
        )
        pd.DataFrame(corpus_rows).to_csv(exp_dir / "table_XAI6b_corpus_composition.csv", index=False)
        log.info("Corpus composition written; Enron pct=%.2f", float(100.0 * merged_counts.get("Enron", 0) / len(df)))
        i_fit, _, _ = index_aligned_split(df)
        fit_texts = df.iloc[i_fit]["text"].astype(str).tolist()
        fit_src = df.iloc[i_fit]["source3"].to_numpy()

        vec = CountVectorizer(min_df=5, binary=True, ngram_range=(1, 1), token_pattern=r"(?u)\b\w+\b")
        X = vec.fit_transform(fit_texts)
        vocab = np.asarray(vec.get_feature_names_out())
        df_counts = np.asarray(X.sum(axis=0)).ravel()

        source_specific: dict = {}
        for j, tok in enumerate(vocab):
            if df_counts[j] < 20:
                continue
            rows = X[:, j].nonzero()[0]
            srcs = fit_src[rows]
            vals, counts = np.unique(srcs, return_counts=True)
            share = float(counts.max() / counts.sum())
            if share > 0.90:
                source_specific[str(tok)] = {
                    "source": str(vals[counts.argmax()]),
                    "share": share,
                    "df": int(df_counts[j]),
                }

        baseline_share = len(source_specific) / max(len(vocab), 1)
        log.info("Vocab=%d source_specific=%d baseline=%.4f", len(vocab), len(source_specific), baseline_share)
        dump_json(cache / "source_specific_tokens.json", source_specific)

        top_path = roots["experiments"] / "E014-classical-attributions" / "table_XAI4_global_top_features.csv"
        if not top_path.exists():
            raise FileNotFoundError(f"Need E014 output: {top_path}")
        tops = pd.read_csv(top_path)
        sets = load_json(cache / "explain_sets.json")

        families = ["logistic_regression", "random_forest", "xgboost"]
        share_rows = []
        audit_rows = []
        labels = load_audit_labels()

        for fam in families:
            fam_top20 = tops[tops["family"] == fam].head(20)
            top_feats = fam_top20["feature"].astype(str).tolist()
            n_src = sum(1 for f in top_feats if is_source_specific_feature(f, source_specific))
            share_top20 = n_src / max(len(top_feats), 1)

            mass_err = mass_ok = float("nan")
            attr_path = cache / f"attrs_{fam}.npz"
            if attr_path.exists():
                data = np.load(attr_path, allow_pickle=True)
                indices = [int(i) for i in data["indices"]]
                attrs = data["attributions"]
                feat = data["feature_names"].astype(str)
                idx_map = {g: i for i, g in enumerate(indices)}
                src_mask = np.array([is_source_specific_feature(str(f), source_specific) for f in feat])
                fam_sets = sets["families"][fam]
                # Use attributed indices only (RF may have reduced S_conf_ok).
                ok_ids = [i for i in fam_sets["S_conf_ok"] if int(i) in idx_map]
                err_ids = [i for i in fam_sets["S_conf_err"] if int(i) in idx_map]
                err_shares = mass_shares_on_mask(attrs, idx_map, err_ids, src_mask)
                ok_shares = mass_shares_on_mask(attrs, idx_map, ok_ids, src_mask)
                mass_err = float(err_shares.mean()) if len(err_shares) else float("nan")
                mass_ok = float(ok_shares.mean()) if len(ok_shares) else float("nan")
            else:
                err_shares = ok_shares = np.asarray([], dtype=float)

            err_mean, err_lo, err_hi = bootstrap_mean_ci(err_shares)
            ok_mean, ok_lo, ok_hi = bootstrap_mean_ci(ok_shares)
            diff, diff_lo, diff_hi = bootstrap_diff_ci(err_shares, ok_shares)
            share_rows.append(
                {
                    "family": fam,
                    "baseline_vocab_source_specific_share": baseline_share,
                    "top20_source_specific_share": share_top20,
                    "n_top20": len(top_feats),
                    "n_top20_source_specific": n_src,
                    "n_mass_conf_err": int(len(err_shares)),
                    "n_mass_conf_ok": int(len(ok_shares)),
                    "attr_mass_source_specific_S_conf_err": mass_err,
                    "attr_mass_err_ci_low": err_lo,
                    "attr_mass_err_ci_high": err_hi,
                    "attr_mass_source_specific_S_conf_ok": mass_ok,
                    "attr_mass_ok_ci_low": ok_lo,
                    "attr_mass_ok_ci_high": ok_hi,
                    "attr_mass_diff_err_minus_ok": diff,
                    "attr_mass_diff_ci_low": diff_lo,
                    "attr_mass_diff_ci_high": diff_hi,
                }
            )

            fam_top30 = tops[tops["family"] == fam].head(30)
            for _, r in fam_top30.iterrows():
                feat = str(r["feature"])
                audit_rows.append(
                    {
                        "family": fam,
                        "rank": int(r["rank"]),
                        "feature": feat,
                        "mean_attribution": float(r["mean_attribution"]),
                        "direction": r["direction"],
                        **audit_fields(feat, labels),
                        "is_source_specific": is_source_specific_feature(feat, source_specific),
                    }
                )

        # Optional DistilBERT tops if already produced
        db_file = roots["experiments"] / "E016-distilbert-attributions" / "table_XAI4b_distilbert_top_words.csv"
        if db_file.exists():
            db = pd.read_csv(db_file).head(30)
            feats20 = db.head(20)["feature"].astype(str).tolist()
            n_src = sum(1 for f in feats20 if f.lower() in source_specific)
            db_mass_err = db_mass_ok = float("nan")
            words_path = cache / "attrs_distilbert_matched_words.json"
            if words_path.exists():
                recs = {int(r["test_idx"]): r for r in load_json(words_path)}
                db_sets = sets["families"]["distilbert_matched"]
                # Same sets as E016: all confident errors and the first 150 confident-correct.
                db_err = []
                db_ok = []
                for gi in db_sets["S_conf_err"]:
                    rec = recs.get(int(gi))
                    if rec is None:
                        continue
                    a = np.abs(np.asarray(rec["attrs"], float))
                    tot = float(a.sum())
                    if tot <= 0:
                        continue
                    mask = np.array([w.lower() in source_specific for w in rec["words"]], dtype=bool)
                    db_err.append(float(a[mask].sum() / tot))
                for gi in list(db_sets["S_conf_ok"])[:150]:
                    rec = recs.get(int(gi))
                    if rec is None:
                        continue
                    a = np.abs(np.asarray(rec["attrs"], float))
                    tot = float(a.sum())
                    if tot <= 0:
                        continue
                    mask = np.array([w.lower() in source_specific for w in rec["words"]], dtype=bool)
                    db_ok.append(float(a[mask].sum() / tot))
                db_err = np.asarray(db_err, dtype=float)
                db_ok = np.asarray(db_ok, dtype=float)
                db_mass_err = float(db_err.mean()) if len(db_err) else float("nan")
                db_mass_ok = float(db_ok.mean()) if len(db_ok) else float("nan")
            else:
                db_err = db_ok = np.asarray([], dtype=float)
            err_mean, err_lo, err_hi = bootstrap_mean_ci(db_err)
            ok_mean, ok_lo, ok_hi = bootstrap_mean_ci(db_ok)
            diff, diff_lo, diff_hi = bootstrap_diff_ci(db_err, db_ok)
            share_rows.append(
                {
                    "family": "distilbert_matched",
                    "baseline_vocab_source_specific_share": baseline_share,
                    "top20_source_specific_share": n_src / max(len(feats20), 1),
                    "n_top20": len(feats20),
                    "n_top20_source_specific": n_src,
                    "n_mass_conf_err": int(len(db_err)),
                    "n_mass_conf_ok": int(len(db_ok)),
                    "attr_mass_source_specific_S_conf_err": db_mass_err,
                    "attr_mass_err_ci_low": err_lo,
                    "attr_mass_err_ci_high": err_hi,
                    "attr_mass_source_specific_S_conf_ok": db_mass_ok,
                    "attr_mass_ok_ci_low": ok_lo,
                    "attr_mass_ok_ci_high": ok_hi,
                    "attr_mass_diff_err_minus_ok": diff,
                    "attr_mass_diff_ci_low": diff_lo,
                    "attr_mass_diff_ci_high": diff_hi,
                }
            )
            for rank, r in enumerate(db.itertuples(index=False), start=1):
                feat = str(r.feature)
                audit_rows.append(
                    {
                        "family": "distilbert_matched",
                        "rank": rank,
                        "feature": feat,
                        "mean_attribution": float(getattr(r, "mean_attribution", np.nan)),
                        "direction": getattr(r, "direction", ""),
                        **audit_fields(feat, labels),
                        "is_source_specific": feat.lower() in source_specific,
                    }
                )

        share_df = pd.DataFrame(share_rows)
        share_df.to_csv(exp_dir / "table_XAI6_source_specific_share.csv", index=False)
        share_df.to_csv(exp_dir / "table_XAI6c_source_mass_intervals.csv", index=False)
        pd.DataFrame(audit_rows).to_csv(exp_dir / "table_XAI5_feature_audit.csv", index=False)

        test = pd.read_parquet(cache / "test_context.parquet")
        test = test.copy()
        test["corpus"] = test["source"].map(map_source3)
        corpus_count_rows = []
        for fam in ["logistic_regression", "random_forest", "xgboost", "distilbert_matched"]:
            p = test[f"{fam}_temperature"].to_numpy()
            pred = (p >= 0.5).astype(int)
            y = test["label"].to_numpy()
            conf = predicted_confidence(p)
            confident = conf >= 0.9
            for corpus, g in test.groupby("corpus", sort=False):
                idx = g.index.to_numpy()
                n_err = int(((pred[idx] != y[idx]) & confident[idx]).sum())
                n_ok = int(((pred[idx] == y[idx]) & confident[idx]).sum())
                corpus_count_rows.append(
                    {
                        "family": fam,
                        "corpus": corpus,
                        "n_confident_error": n_err,
                        "n_confident_correct": n_ok,
                        "n_corpus": int(len(g)),
                    }
                )
        # Keep family order and Enron, SpamAssassin, Ling-Spam order.
        family_order = {
            "logistic_regression": 0,
            "random_forest": 1,
            "xgboost": 2,
            "distilbert_matched": 3,
        }
        corpus_order = {"Enron": 0, "SpamAssassin": 1, "Ling-Spam": 2}
        corpus_df = pd.DataFrame(corpus_count_rows)
        corpus_df["_fam"] = corpus_df["family"].map(family_order)
        corpus_df["_ord"] = corpus_df["corpus"].map(corpus_order)
        corpus_df = corpus_df.sort_values(["_fam", "_ord"]).drop(columns=["_fam", "_ord"])
        corpus_df.to_csv(exp_dir / "table_XAI6d_confident_by_corpus.csv", index=False)
        dump_json(
            exp_dir / "results.json",
            {
                "experiment": "E015-shortcut-features",
                "vocab_size": int(len(vocab)),
                "n_source_specific": int(len(source_specific)),
                "baseline_share": baseline_share,
                "audit_label_source": LABEL_SOURCE,
                "outputs": [
                    "table_XAI5_feature_audit.csv",
                    "table_XAI6_source_specific_share.csv",
                    "table_XAI6b_corpus_composition.csv",
                    "table_XAI6c_source_mass_intervals.csv",
                    "table_XAI6d_confident_by_corpus.csv",
                ],
                "raw_dataset_name_counts": raw_counts,
                "merged_source3_counts": {str(k): int(v) for k, v in merged_counts.items()},
            },
        )
        audit_df = pd.DataFrame(audit_rows)
        audit_counts = (
            audit_df[audit_df["rank"] <= 20]
            .groupby(["family", "audit_label"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=AUDIT_CATEGORIES, fill_value=0)
            .to_dict()
            if len(audit_rows)
            else {}
        )
        dump_json(exp_dir / "audit_label_counts_top20.json", audit_counts)
        (exp_dir / "EXPERIMENT.md").write_text(
            """# E015 shortcut / artefact features

## Purpose
Measure how often top attributions fall on source-corpus-specific tokens, and audit top features.

## Protocol
- Fit binary CountVectorizer(min_df=5) unigrams on the fit partition.
- Map `Assassin` and `SpamAssassin` to one source before source-specific detection (B5).
- Source-specific if df≥20 and >90% of occurrences in one merged source.
- Compare baseline vocabulary share to each family's global top-20 and attribution mass on S_conf_err vs S_conf_ok.
- Run after E016 so the DistilBERT row uses the final top-20 words. DistilBERT attribution mass uses the E016 sets (42 errors, 150 correct).
- Bootstrap 95% intervals for the source-mass means and for the error-minus-correct difference are in `table_XAI6c_source_mass_intervals.csv`.
- Confident errors and confident correct emails per corpus, on the full test set, are in `table_XAI6d_confident_by_corpus.csv`. Confident means calibrated confidence at least 0.9.
- Audit labels come from `scripts/xai/audit_labels.csv`, one label and rationale per feature, judged from its use in the corpus. An author reviewed the top-20 labels. Counts are in `audit_label_counts_top20.json`.
- Function words and fragments are labelled `other`; years are `date_or_temporal_artefact`; features with split usage are `unsure`.
- Corpus composition table includes Enron share (~74.5%).

## Limitations
The audit covers the top 20 features per family because only those were stored. Most DistilBERT top-20 words occur in a single explained email, since E016 averages over occurrences only. Bigram TF-IDF features count as source-specific if any unigram part is. Pooled random split + Enron dominance imply shortcut risk (no cross-corpus test in this round).
""",
            encoding="utf-8",
        )
        log.info("E015 complete")
        return 0
    except Exception as exc:
        log.error("E015 failed: %s\n%s", exc, traceback.format_exc())
        dump_json(exp_dir / "results.json", {"status": "FAIL", "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
