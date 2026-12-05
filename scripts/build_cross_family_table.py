#!/usr/bin/env python3
"""Build Day-4 consolidated cross-family calibration table from E006/E007/E008."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parents[3] / "06_experiments"
OUT_DEFAULT = EXP_ROOT / "E009-cross-family-table" / "table1_cross_family.json"


def ece_cell(metrics: dict, bootstrap: dict | None, key: str) -> dict:
    row = {
        "f1": metrics[key]["f1"],
        "pr_auc": metrics[key]["pr_auc"],
        "mcc": metrics[key]["mcc"],
        "roc_auc": metrics[key]["roc_auc"],
        "ece": metrics[key]["ece"],
    }
    if bootstrap and key in bootstrap:
        row["ece_95_ci"] = bootstrap[key]["percentile_95_ci"]
    return row


def from_e006(path: Path) -> dict:
    d = json.loads(path.read_text())
    # E006 lacked per-method ECE bootstrap; report point ECE only + adaptive-temp delta CI
    return {
        "family": "logistic_regression",
        "source": "E006",
        "split": d["split"],
        "uncalibrated": ece_cell(d["metrics"], None, "uncalibrated"),
        "temperature": ece_cell(d["metrics"], None, "temperature"),
        "adaptive_historical_semantic": ece_cell(d["metrics"], None, "adaptive_historical_semantic"),
        "adaptive_minus_temperature": {
            "observed": d["paired_bootstrap"]["observed_delta"],
            "percentile_95_ci": d["paired_bootstrap"]["percentile_95_ci"],
        },
    }


def from_model_block(name: str, block: dict, split: dict, source: str) -> dict:
    return {
        "family": name,
        "source": source,
        "split": split,
        "uncalibrated": ece_cell(block["metrics"], block.get("bootstrap_ece"), "uncalibrated"),
        "temperature": ece_cell(block["metrics"], block.get("bootstrap_ece"), "temperature"),
        "adaptive_historical_semantic": ece_cell(
            block["metrics"], block.get("bootstrap_ece"), "adaptive_historical_semantic"
        ),
        "adaptive_minus_temperature": {
            "observed": block["paired_bootstrap_adaptive_minus_temperature"]["observed_delta"],
            "percentile_95_ci": block["paired_bootstrap_adaptive_minus_temperature"]["percentile_95_ci"],
        },
    }


def markdown_table(rows: list[dict]) -> str:
    lines = [
        "| Family | Uncal ECE | Temp ECE | Adaptive ECE | Δ Adapt−Temp (95% CI) | F1 | PR-AUC | MCC |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for r in rows:
        delta = r["adaptive_minus_temperature"]
        ci = delta["percentile_95_ci"]
        lines.append(
            "| {family} | {u:.4f} | {t:.4f} | {a:.4f} | {d:+.5f} [{lo:+.5f}, {hi:+.5f}] | {f1:.3f} | {pr:.3f} | {mcc:.3f} |".format(
                family=r["family"],
                u=r["uncalibrated"]["ece"],
                t=r["temperature"]["ece"],
                a=r["adaptive_historical_semantic"]["ece"],
                d=delta["observed"],
                lo=ci[0],
                hi=ci[1],
                f1=r["uncalibrated"]["f1"],
                pr=r["uncalibrated"]["pr_auc"],
                mcc=r["uncalibrated"]["mcc"],
            )
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e006", type=Path, default=EXP_ROOT / "E006-full-corpus-bootstrap" / "results.json")
    parser.add_argument("--e007", type=Path, default=EXP_ROOT / "E007-cross-family-full-corpus" / "results.json")
    parser.add_argument("--e008", type=Path, default=EXP_ROOT / "E008-distilbert-rescore-lr-confound" / "results.json")
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()

    rows = []
    if args.e006.exists():
        rows.append(from_e006(args.e006))
    if args.e007.exists():
        e7 = json.loads(args.e007.read_text())
        for name, block in e7["models"].items():
            rows.append(from_model_block(name, block, e7["split"], "E007"))
    confound = None
    if args.e008.exists():
        e8 = json.loads(args.e008.read_text())
        if "distilbert" in e8:
            rows.append(from_model_block("distilbert", e8["distilbert"], e8["split"], "E008"))
        if "lr_train_size_confound" in e8:
            confound = e8["lr_train_size_confound"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "title": "Table 1 — Cross-family full-corpus calibration (Track B)",
        "protocol": "39,961-row Phase-1 spam/ham; seed 20260913; 28,771/3,197/7,993; 1,000 bootstrap",
        "rows": rows,
        "lr_train_size_confound": confound,
        "markdown": markdown_table(rows),
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path = args.out.with_suffix(".md")
    md_body = [
        "# Table 1 — Cross-family full-corpus calibration (Track B)",
        "",
        "Protocol: 39,961-row Phase-1 spam/ham; seed 20260913; fit/val/test 28,771 / 3,197 / 7,993; 1,000 paired bootstrap resamples.",
        "",
        markdown_table(rows),
    ]
    if confound:
        md_body.extend(
            [
                "## LR train-size confound (same 7,993-row test)",
                "",
                f"- Uncalibrated ECE, fit n=6,400 from fit partition: "
                f"{confound['fit_6400_from_e006_fit']['metrics']['uncalibrated']['ece']:.4f}",
                f"- Uncalibrated ECE, fit n=28,771: "
                f"{confound['fit_28771_e006']['metrics']['uncalibrated']['ece']:.4f}",
                f"- Full−small Δ ECE (95% CI): {confound['uncalibrated_ece_full_minus_small']['observed_delta']:+.5f} "
                f"[{confound['uncalibrated_ece_full_minus_small']['percentile_95_ci'][0]:+.5f}, "
                f"{confound['uncalibrated_ece_full_minus_small']['percentile_95_ci'][1]:+.5f}]",
                "",
            ]
        )
    md_path.write_text("\n".join(md_body), encoding="utf-8")
    print(md_path.read_text())
    print(f"Wrote {args.out} and {md_path}")


if __name__ == "__main__":
    main()
