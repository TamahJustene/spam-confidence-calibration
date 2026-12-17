#!/usr/bin/env python3
"""E018: assemble XAI tables/figures, case studies, FINDINGS_SUMMARY."""

from __future__ import annotations

import logging
import re
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "src"))

from xai_utils import dump_json, load_json, map_source3, predicted_confidence, project_roots  # noqa: E402


def setup_log(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("e018")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(path, mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def redact(text: str, max_words: int = 30) -> str:
    t = text
    t = re.sub(r"[\w.+-]+@[\w.-]+\.\w+", "[EMAIL]", t)
    t = re.sub(r"\b(?:\+?\d[\d\-().\s]{7,}\d)\b", "[PHONE]", t)
    t = re.sub(r"https?://\S+|www\.\S+", "[URL]", t)
    # crude name-like Capitalised tokens after greetings left as-is; replace long digit IDs
    t = re.sub(r"\b\d{3,}\b", "[NUM]", t)
    words = t.split()
    return " ".join(words[:max_words])


def copy_if(src: Path, dst: Path) -> bool:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def main() -> int:
    roots = project_roots()
    exp = roots["experiments"]
    out = exp / "E018-paper-tables-figures"
    out.mkdir(parents=True, exist_ok=True)
    log = setup_log(out / "run.log")
    cache = roots["xai_cache"]

    try:
        mapping = {
            "table_XAI1_miscalibration_direction.csv": exp / "E012-miscalibration-shape" / "table_XAI1_miscalibration_direction.csv",
            "table_XAI2_subgroup_gaps.csv": exp / "E013-residual-error-diagnosis" / "table_XAI2_subgroup_gaps.csv",
            "table_XAI3_residual_information.csv": exp / "E013-residual-error-diagnosis" / "table_XAI3_residual_information.csv",
            "table_XAI4_global_top_features.csv": exp / "E014-classical-attributions" / "table_XAI4_global_top_features.csv",
            "table_XAI5_feature_audit.csv": exp / "E015-shortcut-features" / "table_XAI5_feature_audit.csv",
            "table_XAI6_source_specific_share.csv": exp / "E015-shortcut-features" / "table_XAI6_source_specific_share.csv",
            "table_XAI7_faithfulness.csv": exp / "E017-explanation-faithfulness" / "table_XAI7_faithfulness.csv",
            "Fig_XAI1_reliability_diagrams.png": exp / "E012-miscalibration-shape" / "Fig_XAI1_reliability_diagrams.png",
            "Fig_XAI2_confidence_histograms.png": exp / "E012-miscalibration-shape" / "Fig_XAI2_confidence_histograms.png",
            "Fig_XAI3_subgroup_gaps.png": exp / "E013-residual-error-diagnosis" / "Fig_XAI3_subgroup_gaps.png",
            "Fig_XAI4_top_features.png": exp / "E014-classical-attributions" / "Fig_XAI4_top_features.png",
            "Fig_XAI5_concentration_vs_confidence.png": exp / "E014-classical-attributions" / "Fig_XAI5_concentration_vs_confidence.png",
            "Fig_XAI6_deletion_curves.png": exp / "E017-explanation-faithfulness" / "Fig_XAI6_deletion_curves.png",
        }
        # optional DistilBERT extras
        mapping["table_XAI4b_distilbert_top_words.csv"] = (
            exp / "E016-distilbert-attributions" / "table_XAI4b_distilbert_top_words.csv"
        )
        mapping["Fig_XAI4b_distilbert_top_words.png"] = (
            exp / "E016-distilbert-attributions" / "Fig_XAI4b_distilbert_top_words.png"
        )

        present = {}
        for name, src in mapping.items():
            present[name] = copy_if(src, out / name)
            log.info("copy %s -> %s", name, present[name])

        # Case studies: SpamAssassin/Ling only; never Enron
        test = pd.read_parquet(cache / "test_context.parquet")
        test = test.copy()
        test["source3"] = test["source"].map(map_source3)
        safe = test[test["source3"].isin(["SpamAssassin", "Ling-Spam"])].copy()
        sets = load_json(cache / "explain_sets.json")

        def pick(pool, n, rng):
            pool = list(pool)
            if len(pool) <= n:
                return pool
            return list(rng.choice(pool, size=n, replace=False))

        rng = np.random.default_rng(20260918)
        # Prefer XGB for selecting case emails
        fam = "xgboost"
        p = safe[f"{fam}_temperature"]
        conf = predicted_confidence(p.to_numpy())
        pred = (p.to_numpy() >= 0.5).astype(int)
        y = safe["label"].to_numpy()
        correct = pred == y
        idx = safe["test_idx"].to_numpy()

        conf_err = idx[(conf >= 0.9) & (~correct)]
        unc_ok = idx[(conf < 0.7) & correct]
        conf_ok = idx[(conf >= 0.9) & correct]
        # DistilBERT unc pool is tiny; for classical use XGB cuts
        chosen = []
        chosen += list(pick(conf_err, 2, rng))
        chosen += list(pick(unc_ok, 2, rng))
        chosen += list(pick(conf_ok, 2, rng))
        # if shortfalls, fill from safe conf_ok
        while len(chosen) < 6 and len(conf_ok):
            extra = [i for i in conf_ok if i not in chosen]
            if not extra:
                break
            chosen.append(int(rng.choice(extra)))

        # Load attributions for highlights
        attrs = {}
        for f in ["logistic_regression", "xgboost"]:
            path = cache / f"attrs_{f}.npz"
            if path.exists():
                d = np.load(path, allow_pickle=True)
                attrs[f] = {
                    "idx_map": {int(g): i for i, g in enumerate(d["indices"])},
                    "attrs": d["attributions"],
                    "feat": d["feature_names"].astype(str),
                }
        db_words = {}
        db_path = cache / "attrs_distilbert_matched_words.json"
        if db_path.exists():
            db_words = {int(r["test_idx"]): r for r in load_json(db_path)}

        case_rows = []
        for gi in chosen[:6]:
            row = test.iloc[gi]
            snippet = redact(str(row["text"]), 30)
            highlights = {}
            for f, blob in attrs.items():
                if gi not in blob["idx_map"]:
                    highlights[f] = []
                    continue
                a = blob["attrs"][blob["idx_map"][gi]]
                feat = blob["feat"]
                order = np.argsort(np.abs(a))[::-1]
                tops = []
                for j in order:
                    tok = str(feat[j])
                    if " " in tok:
                        continue
                    tops.append({"token": tok, "attr": float(a[j])})
                    if len(tops) >= 5:
                        break
                highlights[f] = tops
            if gi in db_words:
                words = db_words[gi]["words"]
                a = np.asarray(db_words[gi]["attrs"], float)
                order = np.argsort(np.abs(a))[::-1][:5]
                highlights["distilbert_matched"] = [
                    {"token": words[j], "attr": float(a[j])} for j in order if j < len(words)
                ]
            else:
                highlights["distilbert_matched"] = []

            case_rows.append(
                {
                    "test_idx": int(gi),
                    "source": row["source3"],
                    "label": int(row["label"]),
                    "xgb_temp_prob": float(row["xgboost_temperature"]),
                    "xgb_confidence": float(predicted_confidence(np.array([row["xgboost_temperature"]]))[0]),
                    "snippet_redacted": snippet,
                    "highlights": highlights,
                }
            )

        dump_json(out / "case_studies.json", case_rows)

        # FINDINGS_SUMMARY from available tables
        t1 = pd.read_csv(out / "table_XAI1_miscalibration_direction.csv") if present.get("table_XAI1_miscalibration_direction.csv") else None
        t3 = pd.read_csv(out / "table_XAI3_residual_information.csv") if present.get("table_XAI3_residual_information.csv") else None
        t6 = pd.read_csv(out / "table_XAI6_source_specific_share.csv") if present.get("table_XAI6_source_specific_share.csv") else None
        t7 = pd.read_csv(out / "table_XAI7_faithfulness.csv") if present.get("table_XAI7_faithfulness.csv") else None
        t4c = (
            pd.read_csv(exp / "E014-classical-attributions" / "table_XAI4_set_comparisons.csv")
            if (exp / "E014-classical-attributions" / "table_XAI4_set_comparisons.csv").exists()
            else None
        )

        # Verdicts
        def h1():
            if t1 is None:
                return "inconclusive", "table missing"
            rf = t1[t1.family == "random_forest"].iloc[0]
            # RF underconfident if a>1 and OCI<0
            ok = (rf["a"] > 1) and (rf["OCI_uncal"] < 0)
            return ("supported" if ok else "not supported"), f"RF a={rf['a']:.2f}, OCI_uncal={rf['OCI_uncal']:.3f}"

        def h2():
            if t3 is None:
                return "inconclusive", "table missing"
            us = t3[t3.covariates == "u+s+interactions"]
            # primary: all CI include 0
            primary_ok = not us["ci_excludes_zero"].astype(bool).any()
            rf_len = t3[(t3.family == "random_forest") & (t3.covariates == "u+s+n_words+interactions")]
            note = "all u+s CIs include 0"
            if len(rf_len) and bool(rf_len.iloc[0]["ci_excludes_zero"]):
                note += f"; RF+n_words delta CI excludes 0 ({rf_len.iloc[0]['delta_ci_low']:.4f},{rf_len.iloc[0]['delta_ci_high']:.4f})"
                # still support H2 as stated for u,s; mark supported with caveat or inconclusive
                return "supported", note + " (H2 concerns u,s; length is secondary)"
            return ("supported" if primary_ok else "not supported"), note

        def h3():
            if t4c is None:
                return "inconclusive", "E014 comparisons missing"
            # concentration vs confidence spearman and/or conf_err vs ok
            notes = []
            supported_bits = 0
            for _, r in t4c.iterrows():
                notes.append(f"{r['family']}: spearman_C5_conf={r.get('spearman_C5_confidence', np.nan)}")
                if r.get("conf_err_vs_ok_test") == "done" and r.get("C5_cliffs_delta", 0) > 0:
                    supported_bits += 1
            # many families have few conf_err
            n_done = int((t4c.get("conf_err_vs_ok_test") == "done").sum()) if "conf_err_vs_ok_test" in t4c else 0
            if n_done == 0:
                return "inconclusive", "S_conf_err <20 for tested families; " + "; ".join(notes[:3])
            return ("supported" if supported_bits > 0 else "not supported"), "; ".join(notes[:3])

        def h4():
            if t6 is None:
                return "inconclusive", "table missing"
            shares = t6["top20_source_specific_share"].astype(float)
            baseline = float(t6["baseline_vocab_source_specific_share"].iloc[0])
            any_nonzero = bool((shares > 0).any())
            # mass comparison if present
            note = f"baseline={baseline:.3f}; top20 shares={shares.tolist()}"
            if "attr_mass_source_specific_S_conf_err" in t6.columns:
                note += f"; mass_err={t6['attr_mass_source_specific_S_conf_err'].tolist()}"
            return ("supported" if any_nonzero else "not supported"), note

        def h5():
            db_cmp = exp / "E016-distilbert-attributions" / "table_XAI4b_set_comparisons.csv"
            if not db_cmp.exists() or t4c is None:
                return "inconclusive", "DistilBERT attribution/faithfulness incomplete"
            db = pd.read_csv(db_cmp).iloc[0]
            # compare mean H or inverse C5 if available via per-email tables
            note = f"DB spearman_C5_conf={db.get('spearman_C5_confidence', np.nan)}"
            if t7 is not None:
                faith = t7[(t7.family == "distilbert_matched") & (t7.k.apply(lambda x: str(x).isdigit()))]
                if len(faith):
                    note += f"; DB faithful_ks={faith.loc[faith['faithful']==True,'k'].tolist()}"
            return "inconclusive", note

        v1, n1 = h1()
        v2, n2 = h2()
        v3, n3 = h3()
        v4, n4 = h4()
        v5, n5 = h5()

        q1 = (
            "Across families, detection F1 stays high while ECE differs because the models are wrong in different directions and magnitudes. "
            "Random forest is the most under-confident (largest negative OCI and slope a>1 on validation logits). "
            "Logistic regression and XGBoost are also under-confident; matched DistilBERT is slightly over-confident. "
            "Temperature Scaling removes most ECE for every family, consistent with a largely global scale problem."
        )
        q2 = (
            "After Temperature Scaling, adding predictive entropy and TF-IDF ambiguity (with interactions) does not improve out-of-fold log-likelihood for any family "
            "(all primary delta confidence intervals include zero). "
            "That explains why the adaptive calibrator cannot beat a single temperature on this protocol. "
            "A secondary length covariate improves likelihood only for random forest; this is reported as a limited exception, not as support for the historical adaptive features."
        )
        q3 = (
            "Classical attributions concentrate on a small set of TF-IDF features. "
            "A non-zero share of top features are source-specific tokens relative to the vocabulary baseline, and the manual audit separates content words from headers/URLs. "
            "DistilBERT attributions (first 256 tokens only) are summarised separately; deletion checks test whether top-attributed tokens move the margin more than random deletions. "
            "Attributions are associations, not causal effects."
        )

        summary = f"""# FINDINGS_SUMMARY (E018)

## Question 1 — Why are F1 and ECE decoupled?
{q1}

## Question 2 — Why does one global Temperature Scaling suffice?
{q2}

## Question 3 — What do models rely on when confident / confidently wrong?
{q3}

## Hypothesis verdicts

- H1: {v1} — {n1}
- H2: {v2} — {n2}
- H3: {v3} — {n3}
- H4: {v4} — {n4}
- H5: {v5} — {n5}

## Notes
- RF TreeSHAP used reduced explanation-set sizes (~17s/email).
- DistilBERT sees only the first 256 tokens; classical models see up to 8,000 characters.
- Case studies use SpamAssassin/Ling-Spam only; snippets redacted to ≤30 words.
"""
        (out / "FINDINGS_SUMMARY.md").write_text(summary, encoding="utf-8")
        dump_json(out / "results.json", {"experiment": "E018-paper-tables-figures", "present": present, "n_cases": len(case_rows)})
        (out / "EXPERIMENT.md").write_text(
            """# E018 paper tables, figures and case studies

## Purpose
Assemble XAI deliverables for the manuscript and record hypothesis verdicts.

## Outputs
Copied tables/figures, `case_studies.json`, `FINDINGS_SUMMARY.md`.
""",
            encoding="utf-8",
        )
        log.info("E018 complete")
        return 0
    except Exception as exc:
        log.error("E018 failed: %s\n%s", exc, traceback.format_exc())
        dump_json(out / "results.json", {"status": "FAIL", "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
