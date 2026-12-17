#!/usr/bin/env python3
"""E011: reproduction gate for Paper 2 XAI experiments.

Rebuild test context, refute model drift against locked prediction archives,
and cache fitted classical pipelines + DistilBERT-aligned scores for E012+.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "src"))
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from calibration import (  # noqa: E402
    SemanticFeatureExtractor,
    TemperatureScaler,
    binary_entropy_normalized,
)
from xai_utils import (  # noqa: E402
    SEED_SPLIT,
    dump_json,
    index_aligned_split,
    preprocess_corpus,
    project_roots,
)

# Import make_split / build_models from locked E007 without re-implementing.
_E007_PATH = CODE_ROOT / "scripts" / "run_e007_cross_family_full_corpus.py"
_spec = importlib.util.spec_from_file_location("run_e007_locked", _E007_PATH)
_e007 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_e007)
make_split = _e007.make_split
build_models = _e007.build_models

_E008_PATH = CODE_ROOT / "scripts" / "run_e008_distilbert_rescore_lr_confound.py"
_spec8 = importlib.util.spec_from_file_location("run_e008_locked", _E008_PATH)
_e008 = importlib.util.module_from_spec(_spec8)
assert _spec8.loader is not None
_spec8.loader.exec_module(_e008)


def _setup_log(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("e011")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(path, mode="w", encoding="utf-8")
    sh = logging.StreamHandler(sys.stdout)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _assert_record(name: str, passed: bool, detail: dict) -> dict:
    return {"name": name, "pass": bool(passed), **detail}


def main() -> int:
    roots = project_roots()
    exp_dir = roots["experiments"] / "E011-xai-plan"
    cache = roots["xai_cache"]
    cache.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = _setup_log(exp_dir / "run.log")

    assertions: list[dict] = []
    stored_T = {
        "logistic_regression": 0.4110372246530321,
        "random_forest": 0.2653662092995765,
        "xgboost": 0.5794624889707556,
        "distilbert_matched": 1.525844905713439,
    }
    archive_paths = {
        "logistic_regression": roots["experiments"]
        / "E008-distilbert-rescore-lr-confound"
        / "heldout_predictions_lr_fit28771.npz",
        "random_forest": roots["experiments"]
        / "E007-cross-family-full-corpus"
        / "heldout_predictions_random_forest.npz",
        "xgboost": roots["experiments"]
        / "E007-cross-family-full-corpus"
        / "heldout_predictions_xgboost.npz",
        "distilbert_matched": roots["experiments"]
        / "E010-distilbert-full-corpus"
        / "heldout_predictions_distilbert.npz",
    }

    try:
        data_path = roots["data"]
        log.info("Loading %s", data_path)
        df_raw = pd.read_parquet(data_path)
        cols = list(df_raw.columns)
        log.info("Columns: %s", cols)
        if "dataset_name" not in df_raw.columns:
            msg = "No dataset_name/source column found; stopping per work order."
            log.error(msg)
            dump_json(
                exp_dir / "REPRODUCTION_GATE.json",
                {"status": "STOP", "reason": msg, "columns": cols, "assertions": []},
            )
            return 2

        source_counts = df_raw["dataset_name"].value_counts(dropna=False).to_dict()
        log.info("dataset_name counts: %s", source_counts)

        df = preprocess_corpus(df_raw)
        x_fit, x_val, x_test, y_fit, y_val, y_test = make_split(df, SEED_SPLIT)
        sizes_ok = len(y_fit) == 28771 and len(y_val) == 3197 and len(y_test) == 7993
        assertions.append(
            _assert_record(
                "split_sizes",
                sizes_ok,
                {"fit": len(y_fit), "val": len(y_val), "test": len(y_test), "expected": [28771, 3197, 7993]},
            )
        )
        if not sizes_ok:
            raise AssertionError(f"Unexpected split sizes {len(y_fit)}/{len(y_val)}/{len(y_test)}")

        i_fit, i_val, i_test = index_aligned_split(df, SEED_SPLIT)
        y_from_idx = df["label"].to_numpy()[i_test]
        assertions.append(
            _assert_record(
                "index_split_y_matches_make_split",
                np.array_equal(y_from_idx, y_test),
                {"n_mismatch": int(np.sum(y_from_idx != y_test))},
            )
        )
        texts_from_idx = df["text"].astype(str).tolist()
        text_mismatch = sum(1 for j, t in zip(i_test, x_test) if texts_from_idx[int(j)] != t)
        assertions.append(
            _assert_record(
                "index_split_text_matches_make_split",
                text_mismatch == 0,
                {"n_mismatch": int(text_mismatch)},
            )
        )

        archives = {k: np.load(v) for k, v in archive_paths.items()}
        for fam, arch in archives.items():
            y_arch = arch["y_true"]
            ok = np.array_equal(y_test, y_arch)
            assertions.append(
                _assert_record(
                    f"y_test_equals_archive_{fam}",
                    ok,
                    {
                        "n": int(len(y_test)),
                        "n_mismatch": int(np.sum(y_test != y_arch)),
                        "archive": str(archive_paths[fam]),
                    },
                )
            )
            if not ok:
                raise AssertionError(f"y_test mismatch vs {fam}")

        # Refit classical models
        lr = Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2)),
                (
                    "clf",
                    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED_SPLIT),
                ),
            ]
        )
        models = {"logistic_regression": lr}
        models.update(build_models(SEED_SPLIT))

        refit_probs_test = {}
        refit_probs_val = {}
        refit_T = {}
        for name, model in models.items():
            log.info("Fitting %s", name)
            model.fit(x_fit, y_fit)
            p_val = model.predict_proba(x_val)[:, 1]
            p_test = model.predict_proba(x_test)[:, 1]
            temp = TemperatureScaler().fit(y_val, p_val)
            refit_probs_test[name] = p_test
            refit_probs_val[name] = p_val
            refit_T[name] = float(temp.temperature)
            joblib.dump(model, cache / f"pipeline_{name}.joblib")

            arch = archives[name]["uncalibrated"]
            max_abs = float(np.max(np.abs(p_test - arch)))
            ok = max_abs <= 1e-5
            assertions.append(
                _assert_record(
                    f"uncalibrated_probs_match_{name}",
                    ok,
                    {"max_abs_diff": max_abs, "tol": 1e-5},
                )
            )
            if not ok:
                raise AssertionError(f"Uncalibrated prob mismatch for {name}: max_abs={max_abs}")

            t_ok = abs(refit_T[name] - stored_T[name]) <= 1e-4
            assertions.append(
                _assert_record(
                    f"temperature_match_{name}",
                    t_ok,
                    {"refit_T": refit_T[name], "stored_T": stored_T[name], "tol": 1e-4},
                )
            )
            if not t_ok:
                raise AssertionError(
                    f"Temperature mismatch for {name}: {refit_T[name]} vs {stored_T[name]}"
                )

        # DistilBERT rescoring
        ckpt = (
            roots["experiments"]
            / "E010-distilbert-full-corpus"
            / "checkpoints"
            / "distilbert-e006-fit"
        )
        if not ckpt.exists():
            msg = f"DistilBERT checkpoint missing at {ckpt}"
            log.error(msg)
            dump_json(
                exp_dir / "REPRODUCTION_GATE.json",
                {
                    "status": "STOP",
                    "reason": msg,
                    "assertions": assertions,
                    "dataset_name_counts": source_counts,
                },
            )
            return 3

        log.info("Rescoring DistilBERT from %s", ckpt)
        device = torch.device("cpu")
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
        model = AutoModelForSequenceClassification.from_pretrained(str(ckpt))
        model.to(device)
        model.eval()
        test_ds = _e008.EmailDataset(x_test, y_test.tolist(), tokenizer, 256)
        val_ds = _e008.EmailDataset(x_val, y_val.tolist(), tokenizer, 256)
        test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)
        val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
        p_test_db, y_chk = _e008.predict_proba(model, test_loader, device)
        p_val_db, _ = _e008.predict_proba(model, val_loader, device)
        assert np.array_equal(y_chk, y_test)
        arch_db = archives["distilbert_matched"]["uncalibrated"]
        max_abs_db = float(np.max(np.abs(p_test_db - arch_db)))
        ok_db = max_abs_db <= 1e-3
        assertions.append(
            _assert_record(
                "uncalibrated_probs_match_distilbert_matched",
                ok_db,
                {"max_abs_diff": max_abs_db, "tol": 1e-3, "checkpoint": str(ckpt)},
            )
        )
        if not ok_db:
            raise AssertionError(f"DistilBERT score mismatch: max_abs={max_abs_db}")

        temp_db = TemperatureScaler().fit(y_val, p_val_db)
        refit_T["distilbert_matched"] = float(temp_db.temperature)
        t_ok_db = abs(refit_T["distilbert_matched"] - stored_T["distilbert_matched"]) <= 1e-4
        assertions.append(
            _assert_record(
                "temperature_match_distilbert_matched",
                t_ok_db,
                {
                    "refit_T": refit_T["distilbert_matched"],
                    "stored_T": stored_T["distilbert_matched"],
                    "tol": 1e-4,
                },
            )
        )
        if not t_ok_db:
            raise AssertionError("DistilBERT temperature mismatch")

        refit_probs_test["distilbert_matched"] = p_test_db
        refit_probs_val["distilbert_matched"] = p_val_db

        # Semantic features + u/s on test and val for each family
        sem = SemanticFeatureExtractor().fit(x_fit, y_fit)
        s_test = sem.transform(x_test)
        s_val = sem.transform(x_val)
        joblib.dump(sem, cache / "semantic_feature_extractor.joblib")

        rows = []
        for local_i, row_i in enumerate(i_test):
            row = {
                "test_idx": int(local_i),
                "row_id": int(row_i),
                "label": int(y_test[local_i]),
                "text": x_test[local_i],
                "n_chars": int(len(x_test[local_i])),
                "n_words": int(len(x_test[local_i].split())),
                "source": str(df.iloc[int(row_i)]["dataset_name"]),
                "s_semantic": float(s_test[local_i]),
            }
            for fam in archive_paths:
                arch = archives[fam]
                row[f"{fam}_uncalibrated"] = float(arch["uncalibrated"][local_i])
                row[f"{fam}_temperature"] = float(arch["temperature"][local_i])
                row[f"{fam}_adaptive"] = float(arch["adaptive_historical_semantic"][local_i])
                u = float(binary_entropy_normalized(np.array([arch["uncalibrated"][local_i]]))[0])
                row[f"{fam}_u"] = u
            rows.append(row)
        test_ctx = pd.DataFrame(rows)
        test_ctx.to_parquet(cache / "test_context.parquet", index=False)

        # Validation context (probabilities + u/s) for subgroup cut points later
        val_rows = []
        for local_i, row_i in enumerate(i_val):
            row = {
                "val_idx": int(local_i),
                "row_id": int(row_i),
                "label": int(y_val[local_i]),
                "text": x_val[local_i],
                "n_chars": int(len(x_val[local_i])),
                "n_words": int(len(x_val[local_i].split())),
                "source": str(df.iloc[int(row_i)]["dataset_name"]),
                "s_semantic": float(s_val[local_i]),
            }
            for fam, p_val in refit_probs_val.items():
                row[f"{fam}_uncalibrated"] = float(p_val[local_i])
                temp = TemperatureScaler()
                temp.temperature = stored_T[fam]
                row[f"{fam}_temperature"] = float(temp.transform(np.array([p_val[local_i]]))[0])
                row[f"{fam}_u"] = float(binary_entropy_normalized(np.array([p_val[local_i]]))[0])
            val_rows.append(row)
        pd.DataFrame(val_rows).to_parquet(cache / "val_context.parquet", index=False)

        np.savez_compressed(
            cache / "split_indices.npz",
            i_fit=i_fit,
            i_val=i_val,
            i_test=i_test,
            seed=np.array([SEED_SPLIT]),
        )
        dump_json(cache / "stored_temperatures.json", stored_T)

        all_pass = all(a["pass"] for a in assertions)
        payload = {
            "status": "PASS" if all_pass else "FAIL",
            "seed": SEED_SPLIT,
            "columns": cols,
            "dataset_name_counts": {str(k): int(v) for k, v in source_counts.items()},
            "source_column": "dataset_name",
            "source_note": "Values include Enron, Assassin, SpamAssassin, Ling (SpamAssassin appears under two labels).",
            "split": {"fit": 28771, "val": 3197, "test": 7993},
            "checkpoint": str(ckpt),
            "refit_temperatures": refit_T,
            "assertions": assertions,
            "cache_files": [
                "pipeline_logistic_regression.joblib",
                "pipeline_random_forest.joblib",
                "pipeline_xgboost.joblib",
                "semantic_feature_extractor.joblib",
                "test_context.parquet",
                "val_context.parquet",
                "split_indices.npz",
                "stored_temperatures.json",
            ],
        }
        dump_json(exp_dir / "REPRODUCTION_GATE.json", payload)
        dump_json(
            exp_dir / "results.json",
            {
                "experiment": "E011-xai-plan",
                "purpose": "Reproduction gate + preregistration before XAI experiments E012–E018.",
                "status": payload["status"],
                "n_assertions": len(assertions),
                "n_passed": sum(1 for a in assertions if a["pass"]),
            },
        )
        (exp_dir / "EXPERIMENT.md").write_text(
            """# E011 XAI plan / reproduction gate

## Purpose
Prove that the locked prediction archives can be rebuilt from `unified.parquet` and the E010 DistilBERT checkpoint before any explainability experiment starts. Preregister H1–H5.

## Protocol
- Preprocess: drop missing text/label; truncate text to 8,000 characters.
- Split: import `make_split` from locked `run_e007` with seed 20260913; assert 28,771 / 3,197 / 7,993.
- Align `y_test` to archives for LR, RF, XGBoost, matched DistilBERT.
- Refit classical pipelines; assert max |Δp| ≤ 1e-5 and |ΔT| ≤ 1e-4.
- Rescore DistilBERT checkpoint; assert max |Δp| ≤ 1e-3 and |ΔT| ≤ 1e-4.
- Cache pipelines and `test_context.parquet` / `val_context.parquet` under `xai_cache/` only.

## Command
```bash
.venv/bin/python scripts/xai/run_e011_reproduction_gate.py
```

## Seed
20260913

## Outputs
- `PREREGISTRATION.md`
- `REPRODUCTION_GATE.json`
- `results.json`, `run.log`, `EXPERIMENT.md`
- caches in `05_code/phishing-calibration/xai_cache/` (not committed)

## Result
See `REPRODUCTION_GATE.json` status field.

## Interpretation
A PASS unlocks E012–E018. Any FAIL stops the XAI programme until Dr Sop reviews the failing numbers.

## Limitations
`dataset_name` uses Assassin and SpamAssassin as separate labels; both are SpamAssassin-family sources.
""",
            encoding="utf-8",
        )
        # Ensure preregistration is present in experiment folder (canonical copy already written).
        log.info("E011 status=%s (%d assertions)", payload["status"], len(assertions))
        return 0 if all_pass else 1

    except Exception as exc:
        log.error("E011 failed: %s\n%s", exc, traceback.format_exc())
        dump_json(
            exp_dir / "REPRODUCTION_GATE.json",
            {
                "status": "FAIL",
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "assertions": assertions,
            },
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
