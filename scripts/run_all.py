#!/usr/bin/env python
"""Run the full reproducible analysis pipeline."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MATPLOTLIB_CONFIG = PROJECT_ROOT / "outputs/.matplotlib"

PYTHON_STEPS = [
    "01_profile_data.py",
    "02_eda_tables.py",
    "03_eda_figures.py",
    "04_preprocessing.py",
    "05_run_models.py",
]


def main() -> None:
    MATPLOTLIB_CONFIG.mkdir(parents=True, exist_ok=True)
    environment = os.environ | {"MPLCONFIGDIR": str(MATPLOTLIB_CONFIG)}

    for script in PYTHON_STEPS:
        run([sys.executable, str(PROJECT_ROOT / "scripts" / script)], environment)

    if shutil.which("typst"):
        run(
            ["typst", "compile", "--root", ".", "report.typ", "outputs/report.pdf"],
            environment,
        )
    else:
        print("Skipped PDF compilation: typst is not available.")


def run(command: list[str], environment: dict[str, str]) -> None:
    print(f"Running: {' '.join(command)}")
    _ = subprocess.run(command, cwd=PROJECT_ROOT, env=environment, check=True)


if __name__ == "__main__":
    main()
