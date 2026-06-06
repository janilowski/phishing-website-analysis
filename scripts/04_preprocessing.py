#!/usr/bin/env python
"""Create preprocessing checks for the report."""

from __future__ import annotations

from pathlib import Path

from phishing_project.data import write_csv
from phishing_project.preprocessing import (
    load_dataframe,
    make_split,
    preprocessing_summary,
    split_class_counts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = load_dataframe(PROJECT_ROOT / "PhishingData.arff")
    split = make_split(df)

    write_csv(
        PROJECT_ROOT / "outputs/tables/preprocessing_summary.csv", preprocessing_summary(df, split)
    )
    write_csv(PROJECT_ROOT / "outputs/tables/split_class_counts.csv", split_class_counts(split))

    print("Wrote outputs/tables/preprocessing_summary.csv")
    print("Wrote outputs/tables/split_class_counts.csv")


if __name__ == "__main__":
    main()
