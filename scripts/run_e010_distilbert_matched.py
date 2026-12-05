#!/usr/bin/env python3
"""E010: DistilBERT fine-tune on the E006 fit split (matched train size).

Supervisor 2026-10-13: LR, RF, and XGBoost were fit on 28,771 rows (seed
20260913). The E002 DistilBERT checkpoint was a 4,000-row smoke run. This
script retrains DistilBERT on the E006 fit partition only, with the E002
hyperparameters (2 epochs, lr 2e-5, max length 256, warmup 0.1, effective
batch 16). Validation is used for checkpoint selection and for fitting
calibrators. The 7,993-row test set is scored once, with the same 1,000
paired bootstrap as E006–E008.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "e008", Path(__file__).resolve().parent / "run_e008_distilbert_rescore_lr_confound.py"
)
e008 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(e008)

APPLY_ROOT = Path(__file__).resolve().parents[7]
DEFAULT_DATA = APPLY_ROOT / "_shared" / "datasets" / "phishing-phase1" / "unified.parquet"
EXP_DIR = Path(__file__).resolve().parents[3] / "06_experiments" / "E010-distilbert-full-corpus"
E006_SEED = 20260913


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def epoch_loader(dataset, batch_size: int, seed: int, epoch: int, skip_micro: int = 0):
    n = len(dataset)
    g = torch.Generator().manual_seed(int(seed) + int(epoch))
    perm = torch.randperm(n, generator=g).tolist()
    start = min(int(skip_micro) * int(batch_size), n)
    return DataLoader(Subset(dataset, perm[start:]), batch_size=batch_size, shuffle=False)


def dump_train_state(path: Path, **payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--seed", type=int, default=E006_SEED)
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4, help="Micro-batch. Effective batch is micro * grad-accum.")
    parser.add_argument("--grad-accum", type=int, default=4, help="4*4 = 16, matching E002 batch size on low RAM.")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after N optimizer steps (timing probe).")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue from checkpoints/train_state.pt if present.")
    parser.add_argument(
        "--save-every",
        type=int,
        default=200,
        help="Write train_state.pt every N optimizer steps so a reboot can resume mid-epoch.",
    )
    parser.add_argument("--out-dir", type=Path, default=EXP_DIR)
    args = parser.parse_args()

    if (args.out_dir / "results.json").exists() and args.max_steps is None:
        print(f"already finished: {args.out_dir / 'results.json'}", flush=True)
        return

    if args.batch_size * args.grad_accum != 16:
        print(
            f"warning: effective batch {args.batch_size * args.grad_accum} != E002 batch 16",
            flush=True,
        )

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} model={args.model}", flush=True)

    df = pd.read_parquet(args.data).dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.slice(0, 8000)
    df["label"] = df["label"].astype(int)
    x_fit, x_val, x_test, y_fit, y_val, y_test = e008.make_split(df, args.seed)
    assert len(y_fit) == 28771 and len(y_val) == 3197 and len(y_test) == 7993, (
        len(y_fit),
        len(y_val),
        len(y_test),
    )
    print(f"split fit={len(y_fit)} val={len(y_val)} test={len(y_test)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    model.to(device)

    train_ds = e008.EmailDataset(x_fit, y_fit.tolist(), tokenizer, args.max_length)
    val_loader = DataLoader(
        e008.EmailDataset(x_val, y_val.tolist(), tokenizer, args.max_length),
        batch_size=max(args.batch_size, 8),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    micro_per_epoch = int(np.ceil(len(train_ds) / args.batch_size))
    opt_steps_per_epoch = int(np.ceil(micro_per_epoch / args.grad_accum))
    total_opt_steps = max(1, opt_steps_per_epoch * args.epochs)
    if args.max_steps is not None:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    warmup = int(total_opt_steps * args.warmup_ratio)
    sched = get_linear_schedule_with_warmup(opt, warmup, total_opt_steps)

    from metrics import eval_probs

    args.out_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.out_dir / "checkpoints" / "train_state.pt"
    history = []
    best_val_f1 = -1.0
    best_state = None
    opt_step = 0
    start_epoch = 1
    skip_micro = 0
    t0 = time.perf_counter()
    prior_elapsed = 0.0
    losses_resume: list[float] = []

    def snapshot(epoch: int, micro_done: int, epoch_complete: bool, losses: list[float]) -> dict:
        return {
            "epoch": epoch,
            "epoch_complete": epoch_complete,
            "micro_done": micro_done,
            "opt_step": opt_step,
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "best_val_f1": best_val_f1,
            "best_state": best_state,
            "history": history,
            "losses": losses,
            "elapsed_sec": round(prior_elapsed + time.perf_counter() - t0, 1),
        }

    if args.resume and state_path.exists():
        try:
            st = torch.load(state_path, map_location="cpu", weights_only=False)
        except TypeError:
            st = torch.load(state_path, map_location="cpu")
        model.load_state_dict(st["model"])
        model.to(device)
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        best_val_f1 = float(st["best_val_f1"])
        best_state = st["best_state"]
        history = list(st["history"])
        opt_step = int(st["opt_step"])
        prior_elapsed = float(st.get("elapsed_sec", 0.0))
        losses_resume = list(st.get("losses") or [])
        if st.get("epoch_complete", True):
            start_epoch = int(st["epoch"]) + 1
            skip_micro = 0
            losses_resume = []
        else:
            start_epoch = int(st["epoch"])
            skip_micro = int(st.get("micro_done", 0))
        print(
            f"resume epoch={st['epoch']} complete={st.get('epoch_complete', True)} "
            f"next={start_epoch} skip_micro={skip_micro} opt_step={opt_step} "
            f"best_val_f1={best_val_f1:.4f}",
            flush=True,
        )
    stop = False
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        losses = list(losses_resume) if epoch == start_epoch else []
        losses_resume = []
        opt.zero_grad(set_to_none=True)
        pending = 0
        micro_done = skip_micro if epoch == start_epoch else 0
        skip_this = skip_micro if epoch == start_epoch else 0
        loader = epoch_loader(train_ds, args.batch_size, args.seed, epoch, skip_this)
        pbar = tqdm(
            loader,
            desc=f"epoch {epoch}/{args.epochs}",
            initial=skip_this,
            total=micro_per_epoch,
        )
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            pending += 1
            losses.append(float(loss.item() * args.grad_accum))
            micro_done += 1
            if pending == args.grad_accum:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                pending = 0
                opt_step += 1
                if args.save_every and opt_step % args.save_every == 0:
                    dump_train_state(
                        state_path,
                        **snapshot(epoch, micro_done, False, losses),
                    )
                    print(f"autosave opt_step={opt_step} micro={micro_done}/{micro_per_epoch}", flush=True)
                if args.max_steps is not None and opt_step >= args.max_steps:
                    stop = True
                    break
        if pending and not stop:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            opt_step += 1
        if stop:
            dump_train_state(state_path, **snapshot(epoch, micro_done, False, losses))
            break
        val_prob, val_y = e008.predict_proba(model, val_loader, device)
        val_metrics = eval_probs(val_y, val_prob)
        row = {
            "epoch": epoch,
            "optimizer_steps": opt_step,
            "train_loss": float(np.mean(losses)) if losses else None,
            "val": val_metrics,
            "elapsed_sec": round(prior_elapsed + time.perf_counter() - t0, 1),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        dump_train_state(state_path, **snapshot(epoch, micro_done, True, []))
        print(f"saved epoch {epoch} {state_path}", flush=True)

    elapsed = round(prior_elapsed + time.perf_counter() - t0, 1)
    if best_state is not None and args.max_steps is None:
        model.load_state_dict(best_state)
        model.to(device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.out_dir / "checkpoints" / "distilbert-e006-fit"
    if args.max_steps is None:
        ckpt.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ckpt)
        tokenizer.save_pretrained(ckpt)

    payload = {
        "experiment": "E010-distilbert-full-corpus",
        "purpose": "Matched DistilBERT fine-tune on the E006 28,771-row fit split.",
        "data": str(args.data),
        "split": {"fit": len(y_fit), "validation": len(y_val), "test": len(y_test), "seed": args.seed},
        "hyperparameters": {
            "model": args.model,
            "epochs": args.epochs,
            "micro_batch": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch": args.batch_size * args.grad_accum,
            "lr": args.lr,
            "max_length": args.max_length,
            "warmup_ratio": args.warmup_ratio,
            "note": "Effective batch 16 matches E002. Micro-batch is smaller only to fit CPU RAM.",
        },
        "device": str(device),
        "optimizer_steps": opt_step,
        "train_elapsed_sec": elapsed,
        "max_steps": args.max_steps,
        "history": history,
        "checkpoint": str(ckpt) if args.max_steps is None else None,
    }

    if args.max_steps is None and not args.skip_eval:
        test_loader = DataLoader(
            e008.EmailDataset(x_test, y_test.tolist(), tokenizer, args.max_length),
            batch_size=max(args.batch_size, 8),
        )
        p_val, y_val_chk = e008.predict_proba(model, val_loader, device)
        p_test, y_test_chk = e008.predict_proba(model, test_loader, device)
        assert np.array_equal(y_val_chk, np.asarray(y_val))
        assert np.array_equal(y_test_chk, np.asarray(y_test))
        pack = e008.calibrate_and_eval(
            y_val,
            p_val,
            y_test,
            p_test,
            x_val,
            x_test,
            x_fit,
            y_fit,
            resamples=args.resamples,
            seed=args.seed,
        )
        preds = pack.pop("predictions")
        np.savez_compressed(args.out_dir / "heldout_predictions_distilbert.npz", **preds)
        payload["calibration"] = pack
        delta = pack["paired_bootstrap_adaptive_minus_temperature"]
        print(
            json.dumps(
                {
                    "ece": {k: pack["metrics"][k]["ece"] for k in pack["metrics"]},
                    "adaptive_minus_temperature": delta["observed_delta"],
                    "ci": delta["percentile_95_ci"],
                },
                indent=2,
            ),
            flush=True,
        )

    (args.out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_dir / 'results.json'} elapsed_sec={elapsed}", flush=True)


if __name__ == "__main__":
    main()
