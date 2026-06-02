"""Exploratory data analysis helpers."""

from __future__ import annotations

import math
from collections import Counter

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

    rows: list[dict[str, str | float | int]] = []
    for feature in FEATURE_COLUMNS:
        table = _contingency_table(
            dataset=dataset,
            row_column=feature,
            col_column=TARGET_COLUMN,
        )
        chi2 = _chi_square_statistic(table)
        n = sum(sum(row) for row in table)
        row_count = len(table)
        col_count = len(table[0])
        min_dimension = min(row_count - 1, col_count - 1)
        cramer_v = math.sqrt(chi2 / (n * min_dimension)) if min_dimension > 0 else 0.0
        rows.append(
            {
                "feature": feature,
                "chi_square": round(chi2, 6),
                "cramers_v": round(cramer_v, 6),
                "rows": row_count,
                "columns": col_count,
            }
        )

    return sorted(rows, key=lambda row: float(row["cramers_v"]), reverse=True)


def feature_association_matrix(dataset: Dataset) -> list[dict[str, str | float]]:
    """Compute a Cramer's V matrix between all feature pairs."""

    rows: list[dict[str, str | float]] = []
    for feature_a in FEATURE_COLUMNS:
        for feature_b in FEATURE_COLUMNS:
            table = _contingency_table(
                dataset=dataset,
                row_column=feature_a,
                col_column=feature_b,
            )
            chi2 = _chi_square_statistic(table)
            n = sum(sum(row) for row in table)
            row_count = len(table)
            col_count = len(table[0])
            min_dimension = min(row_count - 1, col_count - 1)
            cramer_v = math.sqrt(chi2 / (n * min_dimension)) if min_dimension > 0 else 0.0
            rows.append(
                {
                    "feature_a": feature_a,
                    "feature_b": feature_b,
                    "cramers_v": round(cramer_v, 6),
                }
            )
    return rows


def _contingency_table(dataset: Dataset, row_column: str, col_column: str) -> list[list[int]]:
    row_values = sorted({row[row_column] for row in dataset.rows})
    col_values = sorted({row[col_column] for row in dataset.rows})
    counts = Counter((row[row_column], row[col_column]) for row in dataset.rows)
    return [
        [counts[(row_value, col_value)] for col_value in col_values]
        for row_value in row_values
    ]


def _chi_square_statistic(table: list[list[int]]) -> float:
    row_totals = [sum(row) for row in table]
    col_totals = [sum(row[column_index] for row in table) for column_index in range(len(table[0]))]
    total = sum(row_totals)

    statistic = 0.0
    for row_index, row in enumerate(table):
        for column_index, observed in enumerate(row):
            expected = row_totals[row_index] * col_totals[column_index] / total
            if expected > 0:
                statistic += (observed - expected) ** 2 / expected
    return statistic

