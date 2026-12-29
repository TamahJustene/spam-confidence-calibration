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
AUDIT_CATEGORIES = ["content_word", "header_or_formatting", "named_entity", "url_or_domain", "other", "unsure"]
LABEL_SOURCE = "ai_assisted_pending_author_review"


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


def mass_share_on_mask(attrs: np.ndarray, indices: list[int], idx_map: dict, id_list, mask: np.ndarray) -> float:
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
    return float(np.mean(shares)) if shares else float("nan")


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
                mass_err = mass_share_on_mask(attrs, indices, idx_map, err_ids, src_mask)
                mass_ok = mass_share_on_mask(attrs, indices, idx_map, ok_ids, src_mask)

            share_rows.append(
                {
                    "family": fam,
                    "baseline_vocab_source_specific_share": baseline_share,
                    "top20_source_specific_share": share_top20,
                    "n_top20": len(top_feats),
                    "n_top20_source_specific": n_src,
                    "attr_mass_source_specific_S_conf_err": mass_err,
                    "attr_mass_source_specific_S_conf_ok": mass_ok,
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
                db_mass_err = db_mass_share(recs, db_sets["S_conf_err"], source_specific)
                db_mass_ok = db_mass_share(recs, list(db_sets["S_conf_ok"])[:150], source_specific)
            share_rows.append(
                {
                    "family": "distilbert_matched",
                    "baseline_vocab_source_specific_share": baseline_share,
                    "top20_source_specific_share": n_src / max(len(feats20), 1),
                    "n_top20": len(feats20),
                    "n_top20_source_specific": n_src,
                    "attr_mass_source_specific_S_conf_err": db_mass_err,
                    "attr_mass_source_specific_S_conf_ok": db_mass_ok,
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

        pd.DataFrame(share_rows).to_csv(exp_dir / "table_XAI6_source_specific_share.csv", index=False)
        pd.DataFrame(audit_rows).to_csv(exp_dir / "table_XAI5_feature_audit.csv", index=False)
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
- Audit labels come from `scripts/xai/audit_labels.csv`, one label and rationale per feature, judged from its use in the corpus. An AI assistant drafted them and they await author review. Counts are in `audit_label_counts_top20.json`.
- Function words, years and fragments are labelled `other`; features with split usage are `unsure`.
- Corpus composition table includes Enron share (~74.5%).

## Limitations
Audit labels are provisional until reviewed by an author. The audit covers the top 20 features per family because only those were stored. Most DistilBERT top-20 words occur in a single explained email, since E016 averages over occurrences only. Bigram TF-IDF features count as source-specific if any unigram part is. Pooled random split + Enron dominance imply shortcut risk (no cross-corpus test in this round).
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
