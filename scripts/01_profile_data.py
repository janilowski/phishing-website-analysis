#!/usr/bin/env python
"""Create first reproducible data-summary outputs."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phishing_project.data import (  # noqa: E402
    class_counts,
    dataset_summary,
    feature_value_counts,
    load_dataset,
    write_csv,
)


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

