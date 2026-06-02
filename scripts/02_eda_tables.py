#!/usr/bin/env python
"""Create first EDA tables for categorical associations."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phishing_project.data import load_dataset, write_csv  # noqa: E402
from phishing_project.eda import (  # noqa: E402
    feature_association_matrix,
    feature_class_counts,
    feature_target_association,
)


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

