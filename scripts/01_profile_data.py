#!/usr/bin/env python
"""Create first reproducible data-summary outputs."""

from __future__ import annotations

from pathlib import Path

from phishing_project.data import (
    class_counts,
    dataset_summary,
    feature_value_counts,
    load_dataset,
    write_csv,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    dataset = load_dataset(PROJECT_ROOT / "PhishingData.arff")

    write_csv(PROJECT_ROOT / "outputs/tables/dataset_summary.csv", dataset_summary(dataset))
    write_csv(PROJECT_ROOT / "outputs/tables/class_counts.csv", class_counts(dataset))
    write_csv(
        PROJECT_ROOT / "outputs/tables/feature_value_counts.csv",
        feature_value_counts(dataset),
    )

    print(f"Loaded {len(dataset.rows)} rows and {len(dataset.feature_columns)} features.")
    print("Wrote outputs/tables/dataset_summary.csv")
    print("Wrote outputs/tables/class_counts.csv")
    print("Wrote outputs/tables/feature_value_counts.csv")


if __name__ == "__main__":
    main()
