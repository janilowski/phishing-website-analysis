#!/usr/bin/env python
"""Export one assumption-check table for all fitted model groups."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phishing_project.data import write_csv  # noqa: E402
from phishing_project.modeling import ASSUMPTION_ROWS, TREE_ASSUMPTION_ROWS  # noqa: E402

TABLES = PROJECT_ROOT / "outputs/tables"


def main() -> None:
    rows = ASSUMPTION_ROWS + TREE_ASSUMPTION_ROWS
    write_csv(TABLES / "assumption_checks.csv", rows)
    print(f"Exported {len(rows)} assumption-check rows.")


if __name__ == "__main__":
    main()
