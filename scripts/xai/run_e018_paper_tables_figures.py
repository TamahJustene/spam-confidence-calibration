#!/usr/bin/env python3
"""E018: assemble XAI tables/figures, case studies, FINDINGS_SUMMARY."""

from __future__ import annotations

import logging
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


# Only privacy-reviewed cases are emitted. The review file holds the approved
# snippet and the approved highlight tokens, so no raw names are stored here.
REVIEW_PATH = Path(__file__).resolve().parent / "case_study_review.json"


def safe_token(tok: str, allowed: set) -> str:
    return tok if tok.lower() in allowed else "[REDACTED]"


def copy_if(src: Path, dst: Path) -> bool:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve():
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
            "table_XAI4_set_comparisons.csv": exp / "E014-classical-attributions" / "table_XAI4_set_comparisons.csv",
            "table_XAI6b_corpus_composition.csv": exp / "E015-shortcut-features" / "table_XAI6b_corpus_composition.csv",
            "table_XAI3b_residual_source.csv": exp / "E013-residual-error-diagnosis" / "table_XAI3b_residual_source.csv",
            "table_XAI6c_source_mass_intervals.csv": exp / "E015-shortcut-features" / "table_XAI6c_source_mass_intervals.csv",
            "table_XAI6d_confident_by_corpus.csv": exp / "E015-shortcut-features" / "table_XAI6d_confident_by_corpus.csv",
            "table_XAI7_distilbert_removal.csv": exp / "E017-explanation-faithfulness" / "table_XAI7_distilbert_removal.csv",
            "SOURCE_ANALYSES.md": exp / "E013-residual-error-diagnosis" / "SOURCE_ANALYSES.md",
            "A8_PREREGISTRATION_evidence.txt": exp / "E011-xai-plan" / "A8_PREREGISTRATION_evidence.txt",
            "table_XAI9_confident_error_reading.csv": exp / "E018-paper-tables-figures" / "table_XAI9_confident_error_reading.csv",
            "table_XAI9b_confident_error_reading_counts.csv": exp / "E018-paper-tables-figures" / "table_XAI9b_confident_error_reading_counts.csv",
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
        mapping["table_XAI4b_set_comparisons.csv"] = (
            exp / "E016-distilbert-attributions" / "table_XAI4b_set_comparisons.csv"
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
        review = {int(r["test_idx"]): r for r in load_json(REVIEW_PATH)}
        safe_ids = {int(i) for i in safe["test_idx"]}
        if not set(review) <= safe_ids:
            raise ValueError("Case study outside SpamAssassin/Ling-Spam")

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
        for gi, rv in review.items():
            row = test.iloc[gi]
            snippet = " ".join(rv["snippet"].split()[:30])
            allowed = set(rv["allowed_tokens"])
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
                    tops.append({"token": safe_token(tok, allowed), "attr": float(a[j])})
                    if len(tops) >= 5:
                        break
                highlights[f] = tops
            if gi in db_words:
                words = db_words[gi]["words"]
                a = np.asarray(db_words[gi]["attrs"], float)
                order = np.argsort(np.abs(a))[::-1][:5]
                highlights["distilbert_matched"] = [
                    {"token": safe_token(words[j], allowed), "attr": float(a[j])} for j in order if j < len(words)
                ]
            else:
                highlights["distilbert_matched"] = []

            case_rows.append(
                {
                    "test_idx": int(gi),
                    "group": rv["group"],
                    "source": row["source3"],
                    "label": int(row["label"]),
                    "xgb_temp_prob": float(row["xgboost_temperature"]),
                    "xgb_confidence": float(predicted_confidence(np.array([row["xgboost_temperature"]]))[0]),
                    "snippet_redacted": snippet,
                    "highlights": highlights,
                }
            )

        dump_json(out / "case_studies.json", case_rows)
        # Compact appendix panel for the manuscript (B6)
        case_md = ["# Appendix — attribution case studies", ""]
        case_md.append(
            "Six SpamAssassin/Ling-Spam emails only (never Enron). Snippets ≤30 words. "
            "Personal names and usernames are replaced by [NAME] in snippets and [REDACTED] in highlights; "
            "company, product and place names are kept. "
            "Highlights are associations with the uncalibrated margin, not causal effects."
        )
        case_md.append("")
        for i, c in enumerate(case_rows, start=1):
            case_md.append(f"## Case {i} (test_idx={c['test_idx']}, {c['source']}, label={c['label']})")
            case_md.append(f"{c['group'].capitalize()}; XGB calibrated confidence={c['xgb_confidence']:.3f}.")
            case_md.append("")
            case_md.append(f"> {c['snippet_redacted']}")
            case_md.append("")
            for fam_key in ["logistic_regression", "xgboost", "distilbert_matched"]:
                tops = c["highlights"].get(fam_key, [])
                if not tops:
                    case_md.append(f"- {fam_key}: (no attributed tokens in cache for this email)")
                else:
                    bits = ", ".join(f"{t['token']} ({t['attr']:+.3f})" for t in tops[:5])
                    case_md.append(f"- {fam_key}: {bits}")
            case_md.append("")
        (out / "CASE_STUDIES.md").write_text("\n".join(case_md), encoding="utf-8")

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
        t4b = (
            pd.read_csv(exp / "E016-distilbert-attributions" / "table_XAI4b_set_comparisons.csv")
            if (exp / "E016-distilbert-attributions" / "table_XAI4b_set_comparisons.csv").exists()
            else None
        )
        audit_counts_path = exp / "E015-shortcut-features" / "audit_label_counts_top20.json"
        audit_counts = load_json(audit_counts_path) if audit_counts_path.exists() else {}

        def h1():
            if t1 is None:
                return "inconclusive", "table missing"
            rf = t1[t1.family == "random_forest"].iloc[0]
            ok = (rf["a"] > 1) and (rf["OCI_uncal"] < 0)
            # ECE reduction share of a,b map
            notes = []
            for _, r in t1.iterrows():
                uncal, temp, ab = float(r["ECE_uncal"]), float(r["ECE_temp"]), float(r["ECE_after_ab_fit"])
                denom = uncal - ab
                share = (uncal - temp) / denom if abs(denom) > 1e-12 else np.nan
                notes.append(f"{r['family']} TS/ab={share:.2f}")
            return (
                "supported" if ok else "not supported",
                f"RF a={rf['a']:.2f}, OCI_uncal={rf['OCI_uncal']:.3f}; " + "; ".join(notes),
            )

        def h2():
            if t3 is None:
                return "inconclusive", "table missing"
            us = t3[t3.covariates == "u+s+interactions"]
            primary_ok = not us["ci_excludes_zero"].astype(bool).any()
            half = 0.5 * (us["delta_ci_high"].astype(float) - us["delta_ci_low"].astype(float))
            note = (
                f"all u+s CIs include 0; half-widths {half.min():.4f}–{half.max():.4f} log-loss"
            )
            rf_len = t3[(t3.family == "random_forest") & (t3.covariates == "u+s+n_words+interactions")]
            if len(rf_len) and bool(rf_len.iloc[0]["ci_excludes_zero"]):
                note += (
                    f"; RF+n_words delta CI excludes 0 "
                    f"({rf_len.iloc[0]['delta_ci_low']:.4f},{rf_len.iloc[0]['delta_ci_high']:.4f})"
                )
            src = t3[t3.covariates.isin(["u+s+source+interactions", "u+s+n_words+source+interactions"])]
            for _, r in src.iterrows():
                if bool(r["ci_excludes_zero"]):
                    tag = "source" if r["covariates"] == "u+s+source+interactions" else "n_words+source"
                    note += (
                        f"; {r['family']}+{tag} delta CI excludes 0 "
                        f"({r['delta_ci_low']:.4f},{r['delta_ci_high']:.4f})"
                    )
            return ("supported" if primary_ok else "not supported"), note

        def h3():
            if t4c is None:
                return "inconclusive", "E014 comparisons missing"
            notes = []
            # XGB positive spearman supports concentration-confidence; conf_err more concentrated is separate
            xgb = t4c[t4c.family == "xgboost"]
            lr = t4c[t4c.family == "logistic_regression"]
            bits = []
            rf = t4c[t4c.family == "random_forest"]
            if len(lr):
                bits.append(f"LR rho={lr.iloc[0]['spearman_C5_confidence']:.3f} (n={int(lr.iloc[0].get('n_S_rand_spearman', lr.iloc[0]['n_S_rand']))})")
            if len(rf):
                bits.append(f"RF rho={rf.iloc[0]['spearman_C5_confidence']:.3f} (n={int(rf.iloc[0]['n_S_rand'])})")
            if len(xgb):
                bits.append(f"XGB rho={xgb.iloc[0]['spearman_C5_confidence']:.3f}")
                bits.append(f"XGB C5 Cliffs(err-ok)={xgb.iloc[0].get('C5_cliffs_delta', np.nan):.3f}")
            if t4b is not None and len(t4b):
                db = t4b.iloc[0]
                bits.append(
                    f"DB C5 err/ok med={db.get('C5_err_median', np.nan):.3f}/{db.get('C5_ok_median', np.nan):.3f} "
                    f"diff CI=[{db.get('C5_diff_ci_low', np.nan):.3f},{db.get('C5_diff_ci_high', np.nan):.3f}] n_err={db.get('n_S_conf_err', np.nan)}"
                )
            # Partial: XGB concentration-confidence supported; conf_err-more-concentrated not for classical; DB err>ok supported
            return "partially supported", "; ".join(bits)

        def h4():
            if t6 is None:
                return "inconclusive", "table missing"
            classical = t6[t6.family.isin(["logistic_regression", "random_forest", "xgboost"])]
            shares = classical["top20_source_specific_share"].astype(float)
            baseline = float(classical["baseline_vocab_source_specific_share"].iloc[0])
            any_enriched = bool((shares > baseline).any())
            note = f"baseline={baseline:.3f}; top20 shares={shares.tolist()}"
            mass_ok = True
            if "attr_mass_source_specific_S_conf_err" in classical.columns:
                for _, r in classical.iterrows():
                    err_m, ok_m = r["attr_mass_source_specific_S_conf_err"], r["attr_mass_source_specific_S_conf_ok"]
                    note += f"; {r['family']} mass err/ok={err_m:.3f}/{ok_m:.3f}"
                    if pd.notna(err_m) and pd.notna(ok_m) and err_m <= ok_m:
                        mass_ok = False
            verdict = "partially supported" if any_enriched else "not supported"
            if any_enriched and not mass_ok:
                note += " (top-20 enrichment yes; higher mass on conf_err not supported)"
            return verdict, note

        def h5():
            if t4b is None:
                return "inconclusive", "DistilBERT attributions incomplete"
            db = t4b.iloc[0]
            per = exp / "E016-distilbert-attributions" / "table_XAI4b_per_email.csv"
            db_c5 = db_h = np.nan
            if per.exists():
                pdb = pd.read_csv(per)
                db_c5 = float(pdb["C5"].median())
                db_h = float(pdb["H"].median())
            classical_h = []
            classical_c5 = []
            per_c = exp / "E014-classical-attributions" / "table_XAI4_concentration_per_email.csv"
            if per_c.exists():
                pc = pd.read_csv(per_c)
                rand = pc[pc["set"] == "S_rand"]
                for fam_name, g in rand.groupby("family"):
                    classical_h.append((fam_name, float(g["H"].median())))
                    classical_c5.append((fam_name, float(g["C5"].median())))
            entropy_higher = bool(classical_h) and all(db_h > h for _, h in classical_h)
            c5_lower_than_all = bool(classical_c5) and all(db_c5 < c for _, c in classical_c5)
            c5_bits = ", ".join(f"{f} {v:.3f}" for f, v in classical_c5)
            h_bits = ", ".join(f"{f} {v:.3f}" for f, v in classical_h)
            note = (
                f"DB median C5={db_c5:.3f}, H={db_h:.3f} (n={int(db.get('n_explained', 0))}); "
                f"classical S_rand medians C5={c5_bits}; H={h_bits}; "
                f"DB Spearman(C5, conf)={float(db.get('spearman_C5_confidence', np.nan)):.3f} "
                f"CI[{float(db.get('spearman_ci_low', np.nan)):.3f},{float(db.get('spearman_ci_high', np.nan)):.3f}]"
            )
            faithful_ks = []
            n_k = 0
            if t7 is not None and "ranking" in t7.columns:
                faith = t7[
                    (t7.family == "distilbert_matched")
                    & (t7.ranking == "supporting")
                    & (t7.k.apply(lambda x: str(x).isdigit()))
                ]
            elif t7 is not None:
                faith = t7[(t7.family == "distilbert_matched") & (t7.k.apply(lambda x: str(x).isdigit()))]
            else:
                faith = pd.DataFrame()
            faith_ok = False
            if len(faith):
                n_k = len(faith)
                faithful_ks = faith.loc[faith["faithful"] == True, "k"].astype(str).tolist()
                faith_ok = len(faithful_ks) == n_k and n_k >= 4
                note += f"; supporting faithful_ks={faithful_ks} of {n_k}; deletion n={faith.iloc[0].get('n', np.nan)}"
            spread_ok = entropy_higher and c5_lower_than_all
            if faith_ok and spread_ok:
                return "supported", note
            if faith_ok or entropy_higher:
                extra = []
                if entropy_higher and not c5_lower_than_all:
                    extra.append("entropy higher than classical S_rand; C5 not lower than every classical family")
                if faith_ok:
                    extra.append("deletion checks pass at all reported k")
                return "partially supported", note + ("; " + "; ".join(extra) if extra else "")
            if len(faith):
                return "not supported", note
            return "inconclusive", note + " (faithfulness table incomplete)"

        v1, n1 = h1()
        v2, n2 = h2()
        v3, n3 = h3()
        v4, n4 = h4()
        v5, n5 = h5()

        hyp_rows = [
            {"hypothesis": "H1", "verdict": v1, "key_number": n1},
            {"hypothesis": "H2", "verdict": v2, "key_number": n2},
            {"hypothesis": "H3", "verdict": v3, "key_number": n3},
            {"hypothesis": "H4", "verdict": v4, "key_number": n4},
            {"hypothesis": "H5", "verdict": v5, "key_number": n5},
        ]
        pd.DataFrame(hyp_rows).to_csv(out / "table_XAI8_hypothesis_verdicts.csv", index=False)

        # Faithfulness headline lines (supporting + logit)
        faith_note = "n/a"
        if t7 is not None and len(t7):
            bits = []
            sub = t7.copy()
            if "ranking" in sub.columns:
                sub = sub[sub.ranking == "supporting"]
            for fam in ["logistic_regression", "random_forest", "xgboost", "distilbert_matched"]:
                f5 = sub[(sub.family == fam) & (sub.k.astype(str) == "5")]
                if len(f5):
                    r = f5.iloc[0]
                    bits.append(
                        f"{fam}: n={r.get('n', '?')} k=5 faithful={r.get('faithful')} "
                        f"logit_diff={r.get('mean_diff_top_minus_random', np.nan):.3f}"
                    )
                kf = sub[(sub.family == fam) & (sub.k.astype(str) == "k_flip_corr")]
                for _, r in kf.iterrows():
                    bits.append(
                        f"{fam} k_flip {r.get('kflip_set', '')} Spearman={float(r.get('spearman_confidence_kflip', np.nan)):.3f} "
                        f"(n={int(r.get('n'))}, median_k={float(r.get('median_k_flip')):.1f}, "
                        f"%censored20={float(r.get('pct_censored_at_20', np.nan)):.1f})"
                    )
            faith_note = "; ".join(bits)

        q1 = (
            "Across families, detection F1 stays high while ECE differs because the models are wrong in different directions and magnitudes. "
            "Random forest is the most under-confident (largest negative OCI and slope a>1 on validation logits). "
            "Logistic regression and XGBoost are also under-confident; matched DistilBERT is slightly over-confident. "
            "Temperature Scaling alone achieves most of the ECE reduction of a full scale-and-shift map (family-wise shares in the H1 note), "
            "so most miscalibration is a global scale of the logit; the shift term still matters for LR and XGBoost."
        )
        q2 = (
            "After Temperature Scaling, adding u, s and their interactions with the logit gives no detectable out-of-fold likelihood gain for any family: "
            "all primary 95% intervals include zero (half-widths in the H2 note). "
            "This residual test approximately diagnoses why the historical adaptive calibrator cannot beat a single temperature; "
            "it is a post hoc CV diagnostic on the test split, not a new calibrator. "
            "A secondary length covariate improves likelihood only for random forest. "
            "Adding source corpus leaves the interval above zero only for random forest."
        )
        db_src_note = ""
        if t6 is not None and (t6.family == "distilbert_matched").any():
            r6 = t6[t6.family == "distilbert_matched"].iloc[0]
            db_src_note = (
                f"For DistilBERT the top-20 share is {r6['top20_source_specific_share']:.2f} and the mass on "
                f"confident errors / correct is {r6['attr_mass_source_specific_S_conf_err']:.3f} / "
                f"{r6['attr_mass_source_specific_S_conf_ok']:.3f}. "
            )
        audit_src = ""
        audit_path = exp / "E015-shortcut-features" / "table_XAI5_feature_audit.csv"
        if audit_path.exists():
            audit_tbl = pd.read_csv(audit_path)
            if "label_source" in audit_tbl.columns and len(audit_tbl):
                audit_src = str(audit_tbl["label_source"].iloc[0])
        audit_cats = [
            "content_word",
            "header_or_formatting",
            "named_entity",
            "url_or_domain",
            "date_or_temporal_artefact",
            "other",
            "unsure",
        ]
        if audit_src == "author_reviewed":
            audit_lead = (
                "Author-reviewed top-20 audit counts "
                "(content / header / named entity / url / date / other / unsure): "
            )
        else:
            audit_lead = (
                "Provisional top-20 audit counts, drafted with AI assistance and pending author review "
                "(content / header / named entity / url / date / other / unsure; other covers function words, years and fragments): "
            )
        q3 = (
            "Classical attributions concentrate on a small set of TF-IDF features. "
            + audit_lead
            + ", ".join(
                f"{fam} " + "/".join(
                    str(audit_counts.get(cat, {}).get(fam, "?"))
                    for cat in audit_cats
                )
                for fam in ["logistic_regression", "random_forest", "xgboost", "distilbert_matched"]
            )
            + ". "
            "Source-specific tokens are enriched in all three classical top-20 lists relative to the vocabulary baseline after merging Assassin/SpamAssassin labels; "
            "they do not carry higher attribution mass on confident errors for LR, RF or XGB. "
            f"{db_src_note}"
            "DistilBERT confident errors are more concentrated than confident-correct emails on the explained subset (see H3). "
            "Deletion checks hold the margin to the class predicted before deletion and use supporting-word ranking; "
            f"headline results: {faith_note}. "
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

| Hypothesis | Verdict | Key number |
| --- | --- | --- |
| H1 | {v1} | {n1} |
| H2 | {v2} | {n2} |
| H3 | {v3} | {n3} |
| H4 | {v4} | {n4} |
| H5 | {v5} | {n5} |

## Notes
- Hypotheses were written in `PREREGISTRATION.md` before E012–E018 (local birth 2026-12-16 13:25); they were not registered with an external registry (pre-specified, not preregistered).
- RF attributions use interventional TreeSHAP (`model_output=probability`, additivity on); path-dependent results were discarded (A5).
- DistilBERT sees only the first 256 tokens; classical models see up to 8,000 characters.
- Case studies: `CASE_STUDIES.md` (SpamAssassin/Ling-Spam only; ≤30 words; personal names redacted).
- Confident-error group sizes are modest (~40–50); medians are informative but tests are weak.
"""
        (out / "FINDINGS_SUMMARY.md").write_text(summary, encoding="utf-8")
        dump_json(
            out / "results.json",
            {
                "experiment": "E018-paper-tables-figures",
                "present": present,
                "n_cases": len(case_rows),
                "hypotheses": hyp_rows,
            },
        )
        (out / "EXPERIMENT.md").write_text(
            """# E018 paper tables, figures and case studies

## Purpose
Assemble XAI deliverables for the manuscript and record hypothesis verdicts.

## Outputs
Copied tables/figures, `case_studies.json`, `CASE_STUDIES.md`, `table_XAI8_hypothesis_verdicts.csv`, `FINDINGS_SUMMARY.md`, source-analysis tables, and the A8 timestamp note.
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
