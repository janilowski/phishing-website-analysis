"""Exploratory data analysis helpers."""

from __future__ import annotations

from collections import Counter

import pandas as pd
from scipy.stats import chi2_contingency
from scipy.stats.contingency import association

from phishing_project.data import CLASS_LABELS, FEATURE_COLUMNS, TARGET_COLUMN, Dataset


def feature_class_counts(dataset: Dataset) -> list[dict[str, str | int]]:
    """Count feature values within each target class."""

    rows: list[dict[str, str | int]] = []
    for feature in FEATURE_COLUMNS:
        counts = Counter((row[feature], row[TARGET_COLUMN]) for row in dataset.rows)
        feature_values = sorted({row[feature] for row in dataset.rows})
        for feature_value in feature_values:
            for class_value in sorted(CLASS_LABELS):
                rows.append(
                    {
                        "feature": feature,
                        "feature_value": feature_value,
                        "class_value": class_value,
                        "class_name": CLASS_LABELS[class_value],
                        "count": counts[(feature_value, class_value)],
                    }
                )
    return rows


def feature_target_association(dataset: Dataset) -> list[dict[str, str | float | int]]:
    """Compute chi-square statistic and Cramer's V for each feature vs target."""

    data = pd.DataFrame(dataset.rows)
    rows: list[dict[str, str | float | int]] = []
    for feature in FEATURE_COLUMNS:
        table = pd.crosstab(data[feature], data[TARGET_COLUMN])
        chi2 = chi2_contingency(table, correction=False).statistic
        cramer_v = association(table, method="cramer", correction=False)
        rows.append(
            {
                "feature": feature,
                "chi_square": round(chi2, 6),
                "cramers_v": round(cramer_v, 6),
                "rows": table.shape[0],
                "columns": table.shape[1],
            }
        )

    return sorted(rows, key=lambda row: float(row["cramers_v"]), reverse=True)


def feature_association_matrix(dataset: Dataset) -> list[dict[str, str | float]]:
    """Compute a Cramer's V matrix between all feature pairs."""

    data = pd.DataFrame(dataset.rows)
    rows: list[dict[str, str | float]] = []
    for feature_a in FEATURE_COLUMNS:
        for feature_b in FEATURE_COLUMNS:
            table = pd.crosstab(data[feature_a], data[feature_b])
            cramer_v = association(table, method="cramer", correction=False)
            rows.append(
                {
                    "feature_a": feature_a,
                    "feature_b": feature_b,
                    "cramers_v": round(cramer_v, 6),
                }
            )
    return rows
