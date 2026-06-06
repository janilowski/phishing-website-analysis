#!/usr/bin/env python
"""Create first EDA tables for categorical associations."""

from __future__ import annotations

from pathlib import Path

from phishing_project.data import load_dataset, write_csv
from phishing_project.eda import (
    feature_association_matrix,
    feature_class_counts,
    feature_target_association,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    dataset = load_dataset(PROJECT_ROOT / "PhishingData.arff")

    write_csv(
        PROJECT_ROOT / "outputs/tables/feature_class_counts.csv",
        feature_class_counts(dataset),
    )
    write_csv(
        PROJECT_ROOT / "outputs/tables/feature_target_association.csv",
        feature_target_association(dataset),
    )
    write_csv(
        PROJECT_ROOT / "outputs/tables/feature_association_matrix.csv",
        feature_association_matrix(dataset),
    )

    print("Wrote outputs/tables/feature_class_counts.csv")
    print("Wrote outputs/tables/feature_target_association.csv")
    print("Wrote outputs/tables/feature_association_matrix.csv")


if __name__ == "__main__":
    main()
