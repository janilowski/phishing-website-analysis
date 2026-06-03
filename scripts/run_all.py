#!/usr/bin/env python
"""Run the full reproducible analysis pipeline."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PYTHON_STEPS = [
    "01_profile_data.py",
    "02_eda_tables.py",
    "03_eda_figures.py",
    "04_preprocessing.py",
    "05_first_models.py",
    "06_tree_models.py",
    "07_final_comparison.py",
    "08_assumption_checks.py",
]


def main() -> None:
    for script in PYTHON_STEPS:
        run([sys.executable, str(PROJECT_ROOT / "scripts" / script)])

    if shutil.which("typst"):
        run(["typst", "compile", "--root", ".", "report/main.typ", "outputs/report.pdf"])
    else:
        print("Skipped PDF compilation: typst is not available.")


def run(command: list[str]) -> None:
    print(f"Running: {' '.join(command)}")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
