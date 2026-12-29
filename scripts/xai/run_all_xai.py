#!/usr/bin/env python3
"""Run E012–E018 in order; continue after failures."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
PY = sys.executable
SCRIPTS = [
    "run_e012_miscalibration_shape.py",
    "run_e013_residual_error.py",
    "run_e014_classical_attributions.py",
    "run_e016_distilbert_attributions.py",
    "run_e015_shortcut_features.py",  # needs the E016 top words
    "run_e017_faithfulness.py",
    "run_e018_paper_tables_figures.py",
]


def main() -> int:
    results = []
    for name in SCRIPTS:
        path = Path(__file__).resolve().parent / name
        print(f"=== {name} ===", flush=True)
        try:
            proc = subprocess.run([PY, str(path)], cwd=str(CODE), check=False)
            results.append({"script": name, "returncode": proc.returncode})
            print(f"=== {name} exit {proc.returncode} ===", flush=True)
        except Exception as exc:
            results.append({"script": name, "returncode": -1, "error": str(exc)})
            print(f"=== {name} ERROR {exc} ===", flush=True)
    failed = [r for r in results if r["returncode"] != 0]
    print("SUMMARY", results, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
