#!/usr/bin/env python
"""Create preprocessing checks for the report."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phishing_project.data import write_csv  # noqa: E402
from phishing_project.preprocessing import (  # noqa: E402
    load_dataframe,
    make_split,
    preprocessing_summary,
    split_class_counts,
)


def main() -> None:
    df = load_dataframe(PROJECT_ROOT / "PhishingData.arff")
    split = make_split(df)

    write_csv(PROJECT_ROOT / "outputs/tables/preprocessing_summary.csv", preprocessing_summary(df, split))
    write_csv(PROJECT_ROOT / "outputs/tables/split_class_counts.csv", split_class_counts(split))

    print("Wrote outputs/tables/preprocessing_summary.csv")
    print("Wrote outputs/tables/split_class_counts.csv")


if __name__ == "__main__":
    main()

