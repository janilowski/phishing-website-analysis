"""Exploratory data analysis helpers."""

from __future__ import annotations

from typing import cast

import pandas as pd
from scipy.stats import chi2_contingency
from scipy.stats.contingency import association

from phishing_project.data import CLASS_LABELS, FEATURE_COLUMNS, TARGET_COLUMN


def feature_class_counts(data: pd.DataFrame) -> pd.DataFrame:
    """Count feature values within each target class."""

    tables: list[pd.DataFrame] = []
    class_values = sorted(CLASS_LABELS)
    for feature in FEATURE_COLUMNS:
        counts = pd.crosstab(data[feature], data[TARGET_COLUMN]).reindex(
            columns=class_values,
            fill_value=0,
        )
        table = cast(
            pd.Series,
            counts.rename_axis(index="feature_value", columns="class_value").stack(),
        ).rename("count").reset_index()
        table.insert(0, "feature", feature)
        table.insert(
            3,
            "class_name",
            table["class_value"].map(CLASS_LABELS),
        )
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def feature_target_association(data: pd.DataFrame) -> pd.DataFrame:
    """Compute chi-square statistic and Cramer's V for each feature vs target."""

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

    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False, ignore_index=True)


def feature_association_matrix(data: pd.DataFrame) -> pd.DataFrame:
    """Compute a Cramer's V matrix between all feature pairs."""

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
    return pd.DataFrame(rows)
