#!/usr/bin/env python3
"""E016: DistilBERT Integrated Gradients attributions (word-level)."""

from __future__ import annotations

import logging
import sys
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from captum.attr import LayerIntegratedGradients
from scipy.stats import spearmanr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "src"))

from xai_utils import (  # noqa: E402
    SEED_BOOTSTRAP_XAI,
    attribution_concentration,
    attribution_entropy,
    bootstrap_ci_mean_diff,
    cliffs_delta,
    dump_json,
    load_json,
    predicted_confidence,
    project_roots,
)


def setup_log(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("e016")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(path, mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def merge_wordpieces(tokens: list[str], attrs: np.ndarray) -> tuple[list[str], np.ndarray]:
    words: list[str] = []
    word_attrs: list[float] = []
    for tok, a in zip(tokens, attrs):
        if tok in {"[CLS]", "[SEP]", "[PAD]"}:
            continue
        if tok.startswith("##") and words:
            words[-1] = words[-1] + tok[2:]
            word_attrs[-1] = word_attrs[-1] + float(a)
        else:
            words.append(tok)
            word_attrs.append(float(a))
    return words, np.asarray(word_attrs, dtype=float)


def main() -> int:
    roots = project_roots()
    exp_dir = roots["experiments"] / "E016-distilbert-attributions"
    cache = roots["xai_cache"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = setup_log(exp_dir / "run.log")

    try:
        test = pd.read_parquet(cache / "test_context.parquet")
        sets = load_json(cache / "explain_sets.json")
        fam = "distilbert_matched"
        fam_sets = sets["families"][fam]
        # Sop A4: ≥500 random + all confident errors + 150 confident-correct.
        planned_rand = list(sets["S_rand"])
        planned_ok = list(fam_sets["S_conf_ok"])
        s_rand = planned_rand[:500]
        s_ok = planned_ok[:150]
        s_unc = list(fam_sets["S_unc"])[:150]
        s_err = list(fam_sets["S_conf_err"])
        log.info(
            "Target sets: S_rand=%d S_conf_err=%d S_conf_ok=%d S_unc=%d",
            len(s_rand),
            len(s_err),
            len(s_ok),
            len(s_unc),
        )

        ckpt = (
            roots["experiments"]
            / "E010-distilbert-full-corpus"
            / "checkpoints"
            / "distilbert-e006-fit"
        )
        device = torch.device("cpu")
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
        model = AutoModelForSequenceClassification.from_pretrained(str(ckpt))
        model.to(device)
        model.eval()
        embedding_layer = model.distilbert.embeddings

        def forward_margin(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = out.logits
            return logits[:, 1] - logits[:, 0]

        lig = LayerIntegratedGradients(forward_margin, embedding_layer)

        def encode(text: str):
            enc = tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=256,
                return_tensors="pt",
            )
            return enc["input_ids"].to(device), enc["attention_mask"].to(device)

        def make_baseline(input_ids: torch.Tensor) -> torch.Tensor:
            baseline = torch.full_like(input_ids, tokenizer.pad_token_id)
            # keep CLS / SEP positions
            baseline[:, 0] = input_ids[:, 0]
            # find SEP (first pad after content often SEP at end of content)
            for b in range(input_ids.size(0)):
                ids = input_ids[b]
                sep_pos = (ids == tokenizer.sep_token_id).nonzero(as_tuple=False)
                if len(sep_pos):
                    baseline[b, sep_pos[0]] = tokenizer.sep_token_id
            return baseline

        def explain_one(text: str, n_steps: int = 50) -> tuple[np.ndarray, list[str], float, float]:
            input_ids, attention_mask = encode(text)
            baseline = make_baseline(input_ids)
            attributions, delta = lig.attribute(
                inputs=input_ids,
                baselines=baseline,
                additional_forward_args=(attention_mask,),
                n_steps=n_steps,
                internal_batch_size=10,
                return_convergence_delta=True,
            )
            # attributions: (1, seq, hidden) -> sum hidden
            token_attr = attributions.sum(dim=-1).squeeze(0).detach().cpu().numpy()
            tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).tolist())
            f_x = float(forward_margin(input_ids, attention_mask).detach().cpu().numpy()[0])
            f_b = float(forward_margin(baseline, attention_mask).detach().cpu().numpy()[0])
            denom = abs(f_x - f_b)
            rel = float(abs(token_attr.sum() - (f_x - f_b)) / denom) if denom > 1e-8 else float("nan")
            return token_attr, tokens, rel, float(delta.detach().cpu().numpy().reshape(-1)[0])

        # Timing probe (reuse the recorded value when every email is already cached)
        cached_path = cache / "attrs_distilbert_matched_words.json"
        prior_path = exp_dir / "results.json"
        prior_per = load_json(prior_path).get("timing_20_sec_per_email") if prior_path.exists() else None
        cached_ids = {int(r["test_idx"]) for r in load_json(cached_path)} if cached_path.exists() else set()
        if prior_per and (set(s_rand) | set(s_ok) | set(s_unc) | set(s_err)) <= cached_ids:
            per = float(prior_per)
            log.info("All emails cached; reusing recorded timing %.2fs/email", per)
        else:
            t0 = time.time()
            for gi in s_rand[:20]:
                explain_one(test.iloc[gi]["text"], n_steps=50)
            elapsed20 = time.time() - t0
            per = elapsed20 / 20
            log.info("Timing 20 emails: %.1fs total, %.2fs/email", elapsed20, per)

        # Project full set size
        n_full = len(set(s_rand) | set(s_ok) | set(s_unc) | set(s_err))
        proj_hours = (n_full * per) / 3600
        if proj_hours > 8:
            s_rand = s_rand[:500]
            s_ok = s_ok[:150]
            s_unc = s_unc[:150]
            n_full = len(set(s_rand) | set(s_ok) | set(s_unc) | set(s_err))
            proj_hours = (n_full * per) / 3600
            log.info("Reduced sets because projection %.1fh > 8h; new projection %.1fh", 8.0, proj_hours)
        # reduced_sets follows the real sizes, not the projection on a resume.
        reduced = (len(s_rand) < len(planned_rand)) or (len(s_ok) < len(planned_ok))
        log.info(
            "Real sizes: S_rand=%d/%d S_conf_err=%d S_conf_ok=%d/%d S_unc=%d reduced_sets=%s",
            len(s_rand),
            len(planned_rand),
            len(s_err),
            len(s_ok),
            len(planned_ok),
            len(s_unc),
            reduced,
        )

        need = sorted(set(s_rand) | set(s_ok) | set(s_unc) | set(s_err))
        log.info(
            "Explaining %d DistilBERT emails (proj %.1fh); reduced_sets=%s",
            len(need),
            (len(need) * per) / 3600,
            reduced,
        )

        def dump_word_cache(path: Path, maps: list[dict], rels: dict[int, float]) -> None:
            tmp = path.with_suffix(".tmp")
            dump_json(
                tmp,
                [
                    {
                        "test_idx": r["test_idx"],
                        "words": r["words"],
                        "attrs": [float(x) for x in np.asarray(r["attrs"]).tolist()],
                        "relative_delta": (
                            None
                            if not np.isfinite(rels.get(int(r["test_idx"]), np.nan))
                            else float(rels[int(r["test_idx"])])
                        ),
                    }
                    for r in maps
                ],
            )
            tmp.replace(path)

        def delta_from_cache(text: str, wattr: np.ndarray) -> float:
            # [CLS]/[SEP]/[PAD] equal the baseline, so their IG is zero and the
            # cached word attributions sum to the full IG total.
            input_ids, attention_mask = encode(text)
            baseline = make_baseline(input_ids)
            with torch.no_grad():
                f_x = float(forward_margin(input_ids, attention_mask).cpu().numpy()[0])
                f_b = float(forward_margin(baseline, attention_mask).cpu().numpy()[0])
            denom = abs(f_x - f_b)
            return float(abs(float(np.sum(wattr)) - (f_x - f_b)) / denom) if denom > 1e-8 else float("nan")

        def explain_with_retry(text: str) -> tuple[list[str], np.ndarray, float]:
            token_attr, tokens, rel, _ = explain_one(text, n_steps=50)
            if rel == rel and rel > 0.05:
                token_attr, tokens, rel, _ = explain_one(text, n_steps=200)
            words, wattr = merge_wordpieces(tokens, token_attr)
            return words, wattr, rel

        words_path = cache / "attrs_distilbert_matched_words.json"
        word_attr_maps: list[dict] = []
        done_ids: set[int] = set()
        records_by_idx: dict[int, dict] = {}
        rel_by_idx: dict[int, float] = {}
        if words_path.exists():
            prev = load_json(words_path)
            prev_map = {int(r["test_idx"]): r for r in prev}
            for gi in need:
                if gi in prev_map:
                    rec = prev_map[gi]
                    wattr = np.asarray(rec["attrs"], dtype=float)
                    word_attr_maps.append(
                        {
                            "test_idx": int(gi),
                            "words": rec["words"],
                            "attrs": wattr,
                        }
                    )
                    done_ids.add(int(gi))
                    raw_rel = rec.get("relative_delta", np.nan)
                    rel = float(raw_rel) if raw_rel is not None else float("nan")
                    rel_by_idx[int(gi)] = rel
                    records_by_idx[int(gi)] = {
                        "test_idx": int(gi),
                        "relative_delta": rel,
                        "C5": attribution_concentration(wattr, 5) if len(wattr) else np.nan,
                        "C20": attribution_concentration(wattr, 20) if len(wattr) else np.nan,
                        "H": attribution_entropy(wattr) if len(wattr) else np.nan,
                        "n_words": int(len(wattr)),
                    }
            n_rel = sum(np.isfinite(rel_by_idx.get(gi, np.nan)) for gi in done_ids)
            log.info(
                "Resuming DistilBERT IG: %d/%d already cached (%d with stored relative_delta)",
                len(done_ids),
                len(need),
                n_rel,
            )

        recover = [gi for gi in need if gi in done_ids and not np.isfinite(rel_by_idx.get(gi, np.nan))]
        if recover:
            log.info("Recovering missing IG relative_delta for %d cached emails (attrs kept)", len(recover))
        attr_index = {int(r["test_idx"]): i for i, r in enumerate(word_attr_maps)}
        for k, gi in enumerate(recover):
            rel = delta_from_cache(test.iloc[gi]["text"], word_attr_maps[attr_index[int(gi)]]["attrs"])
            rel_by_idx[int(gi)] = rel
            records_by_idx[int(gi)]["relative_delta"] = rel
            if (k + 1) % 50 == 0 or (k + 1) == len(recover):
                dump_word_cache(words_path, word_attr_maps, rel_by_idx)
                log.info("Delta recovery %d/%d", k + 1, len(recover))

        todo = [gi for gi in need if gi not in done_ids]
        for k, gi in enumerate(todo):
            words, wattr, rel = explain_with_retry(test.iloc[gi]["text"])
            word_attr_maps.append({"test_idx": int(gi), "words": words, "attrs": wattr})
            attr_index[int(gi)] = len(word_attr_maps) - 1
            rel_by_idx[int(gi)] = rel
            records_by_idx[int(gi)] = {
                "test_idx": int(gi),
                "relative_delta": rel,
                "C5": attribution_concentration(wattr, 5) if len(wattr) else np.nan,
                "C20": attribution_concentration(wattr, 20) if len(wattr) else np.nan,
                "H": attribution_entropy(wattr) if len(wattr) else np.nan,
                "n_words": int(len(words)),
            }
            if (k + 1) % 10 == 0 or (k + 1) == len(todo):
                dump_word_cache(words_path, word_attr_maps, rel_by_idx)
                log.info("Progress %d/%d new (total cached %d/%d)", k + 1, len(todo), len(word_attr_maps), len(need))

        dump_word_cache(words_path, word_attr_maps, rel_by_idx)
        rel_final = [float(rel_by_idx.get(gi, np.nan)) for gi in need]
        records = [records_by_idx[gi] for gi in need if gi in records_by_idx]
        np.savez_compressed(
            cache / "attrs_distilbert_matched_meta.npz",
            indices=np.asarray(need),
            relative_delta=np.asarray(rel_final, dtype=float),
            reduced_sets=np.asarray([reduced]),
            n_S_rand=np.asarray([len(s_rand)]),
            n_S_conf_err=np.asarray([len(s_err)]),
            n_S_conf_ok=np.asarray([len(s_ok)]),
        )

        idx_map = {r["test_idx"]: i for i, r in enumerate(word_attr_maps)}
        p_temp = test["distilbert_matched_temperature"].to_numpy()
        conf = predicted_confidence(p_temp)

        # Global top-20 words over S_rand by mean abs attr
        from collections import defaultdict

        sum_abs = defaultdict(float)
        sum_signed = defaultdict(float)
        counts = defaultdict(int)
        for gi in s_rand:
            rec = word_attr_maps[idx_map[gi]]
            for w, a in zip(rec["words"], rec["attrs"]):
                wl = w.lower()
                sum_abs[wl] += abs(float(a))
                sum_signed[wl] += float(a)
                counts[wl] += 1
        ranked = sorted(sum_abs.keys(), key=lambda w: sum_abs[w] / counts[w], reverse=True)[:20]
        top_rows = []
        for rank, w in enumerate(ranked, start=1):
            mean_attr = sum_signed[w] / counts[w]
            top_rows.append(
                {
                    "family": "distilbert_matched",
                    "rank": rank,
                    "feature": w,
                    "mean_abs_attribution": sum_abs[w] / counts[w],
                    "mean_attribution": mean_attr,
                    "direction": "spam" if mean_attr > 0 else "ham",
                }
            )
        pd.DataFrame(top_rows).to_csv(exp_dir / "table_XAI4b_distilbert_top_words.csv", index=False)

        # Spearman C5 vs confidence on S_rand
        c5_rand = [records[need.index(gi)]["C5"] if False else attribution_concentration(word_attr_maps[idx_map[gi]]["attrs"], 5) for gi in s_rand]
        # fix: use idx_map properly
        c5_rand = [attribution_concentration(word_attr_maps[idx_map[gi]]["attrs"], 5) for gi in s_rand]
        rho, pval = spearmanr(c5_rand, conf[s_rand])
        rng = np.random.default_rng(SEED_BOOTSTRAP_XAI)
        boots = []
        c5_arr = np.asarray(c5_rand, float)
        conf_arr = conf[np.asarray(s_rand)]
        for _ in range(1000):
            b = rng.integers(0, len(c5_arr), size=len(c5_arr))
            r, _ = spearmanr(c5_arr[b], conf_arr[b])
            if np.isfinite(r):
                boots.append(r)
        lo, hi = np.quantile(boots, [0.025, 0.975]) if boots else (np.nan, np.nan)

        def gather(indices):
            c5, h = [], []
            for gi in indices:
                if gi not in idx_map:
                    continue
                a = word_attr_maps[idx_map[gi]]["attrs"]
                c5.append(attribution_concentration(a, 5))
                h.append(attribution_entropy(a))
            return np.asarray(c5, float), np.asarray(h, float)

        c5_err, h_err = gather(s_err)
        c5_ok, h_ok = gather(s_ok)
        compare = {
            "family": fam,
            "n_explained": len(need),
            "n_S_rand": len(s_rand),
            "n_S_conf_err": len(s_err),
            "n_S_conf_ok": len(s_ok),
            "n_S_unc": len(s_unc),
            "reduced_sets": reduced,
            "sec_per_email": per,
            "n_relative_delta": int(np.isfinite(np.asarray(rel_final, float)).sum()),
            "relative_delta_mean": float(np.nanmean(rel_final)),
            "relative_delta_p95": float(np.nanpercentile(rel_final, 95)) if np.isfinite(np.asarray(rel_final, float)).any() else np.nan,
            "frac_rel_delta_gt_0_05": (
                float(np.mean(np.asarray(rel_final, float)[np.isfinite(np.asarray(rel_final, float))] > 0.05))
                if np.isfinite(np.asarray(rel_final, float)).any()
                else np.nan
            ),
            "spearman_C5_confidence": float(rho) if rho == rho else np.nan,
            "spearman_ci_low": float(lo),
            "spearman_ci_high": float(hi),
        }
        if len(c5_err) < 20:
            compare["conf_err_vs_ok_test"] = "not_possible"
            compare["C5_err_median"] = float(np.nanmedian(c5_err)) if len(c5_err) else np.nan
            compare["C5_ok_median"] = float(np.nanmedian(c5_ok)) if len(c5_ok) else np.nan
        else:
            compare.update(
                {
                    "conf_err_vs_ok_test": "done",
                    "C5_err_median": float(np.median(c5_err)),
                    "C5_ok_median": float(np.median(c5_ok)),
                    "C5_cliffs_delta": cliffs_delta(c5_err, c5_ok),
                    "H_err_median": float(np.median(h_err)),
                    "H_ok_median": float(np.median(h_ok)),
                    "H_cliffs_delta": cliffs_delta(h_err, h_ok),
                }
            )
            d, dlo, dhi = bootstrap_ci_mean_diff(c5_err, c5_ok)
            compare.update({"C5_mean_diff": d, "C5_diff_ci_low": dlo, "C5_diff_ci_high": dhi})

        pd.DataFrame(records).to_csv(exp_dir / "table_XAI4b_per_email.csv", index=False)
        pd.DataFrame([compare]).to_csv(exp_dir / "table_XAI4b_set_comparisons.csv", index=False)

        # Simple top-words figure
        fig, ax = plt.subplots(figsize=(6, 4.5))
        g = pd.DataFrame(top_rows).sort_values("mean_abs_attribution")
        colors = ["#F58518" if d == "spam" else "#4C78A8" for d in g["direction"]]
        ax.barh(g["feature"], g["mean_attribution"], color=colors)
        ax.axvline(0, color="0.5", lw=1)
        ax.set_xlabel("Mean word attribution")
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        fig.savefig(exp_dir / "Fig_XAI4b_distilbert_top_words.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        dump_json(
            exp_dir / "results.json",
            {
                "experiment": "E016-distilbert-attributions",
                "note": "DistilBERT sees first 256 tokens only; classical models see up to 8000 characters. Concentration comparable in direction not magnitude.",
                "timing_20_sec_per_email": per,
                "reduced_sets": reduced,
                "compare": compare,
                "set_sizes": {
                    "S_rand": len(s_rand),
                    "S_conf_err": len(s_err),
                    "S_conf_ok": len(s_ok),
                    "S_unc": len(s_unc),
                    "n_explained": len(need),
                },
                "planned_set_sizes": {
                    "S_rand": len(planned_rand),
                    "S_conf_ok": len(planned_ok),
                },
                "outputs": [
                    "table_XAI4b_distilbert_top_words.csv",
                    "table_XAI4b_per_email.csv",
                    "table_XAI4b_set_comparisons.csv",
                    "Fig_XAI4b_distilbert_top_words.png",
                ],
            },
        )
        (exp_dir / "EXPERIMENT.md").write_text(
            f"""# E016 DistilBERT attributions

## Purpose
Word-level Integrated Gradients for matched DistilBERT; compare concentration to classical models.

## Protocol
- Checkpoint E010 `distilbert-e006-fit`, max length 256, CPU, eval mode.
- LayerIntegratedGradients on embeddings; margin = logit_spam - logit_ham.
- Baseline: [PAD] with [CLS]/[SEP] kept; n_steps=50 (200 if relative delta > 0.05).
- Word-piece merge (`##`); drop special tokens.
- Timing probe: {per:.2f}s/email; reduced_sets={reduced}.
- Real sizes: S_rand={len(s_rand)} of {len(planned_rand)}, S_conf_err={len(s_err)}, S_conf_ok={len(s_ok)} of {len(planned_ok)}, S_unc={len(s_unc)}, explained={len(need)}.
- Relative convergence delta recorded for {compare['n_relative_delta']} of {len(need)} emails. Values lost on earlier resumes were recovered from the cached attributions (special tokens carry zero attribution).

## Limitations
DistilBERT sees only the first 256 tokens; classical models see up to 8,000 characters. Concentration values are comparable in direction, not strictly in magnitude.
""",
            encoding="utf-8",
        )
        log.info("E016 complete")
        return 0
    except Exception as exc:
        log.error("E016 failed: %s\n%s", exc, traceback.format_exc())
        dump_json(exp_dir / "results.json", {"status": "FAIL", "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
