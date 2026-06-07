"""Preprocessing utilities shared by model scripts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pandas as pd
from sklearn.model_selection import train_test_split  # pyright: ignore[reportUnknownVariableType]
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from phishing_project.data import (
    ALLOWED_VALUES,
    CLASS_LABELS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2


@dataclass(frozen=True)
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series

def make_split(
    df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE
) -> DataSplit:
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = cast(
        tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
        cast(
            object,
            train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=random_state,
                stratify=y,
            ),
        ),
    )
    return DataSplit(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def one_hot_encoder() -> OneHotEncoder:
    """One-hot encode all discrete feature states."""

    categories = [sorted(ALLOWED_VALUES[column]) for column in FEATURE_COLUMNS]
    return OneHotEncoder(
        categories=categories,
        handle_unknown="ignore",
        sparse_output=False,
    )


def categorical_encoder() -> OrdinalEncoder:
    """Encode each discrete feature as contiguous codes for categorical models."""

    categories = [sorted(ALLOWED_VALUES[column]) for column in FEATURE_COLUMNS]
    return OrdinalEncoder(categories=categories, dtype=int)


def split_class_counts(split: DataSplit) -> pd.DataFrame:
    rows: list[dict[str, str | int]] = []
    for subset, y in [("train", split.y_train), ("test", split.y_test)]:
        counts = y.value_counts().reindex(sorted(CLASS_LABELS), fill_value=0)
        for class_value, count in counts.items():
            class_value = int(cast(int, class_value))
            rows.append(
                {
                    "subset": subset,
                    "class_value": class_value,
                    "class_name": CLASS_LABELS[class_value],
                    "count": int(count),
                }
            )
    return pd.DataFrame(rows)


def preprocessing_summary(df: pd.DataFrame, split: DataSplit) -> pd.DataFrame:
    one_hot_shape = one_hot_encoder().fit_transform(  # pyright: ignore[reportUnknownMemberType]
        split.X_train
    ).shape
    return pd.DataFrame(
        [
            {"metric": "random_state", "value": RANDOM_STATE},
            {"metric": "test_size", "value": TEST_SIZE},
            {"metric": "observations_total", "value": len(df)},
            {"metric": "observations_train", "value": len(split.X_train)},
            {"metric": "observations_test", "value": len(split.X_test)},
            {"metric": "features_state_encoding", "value": len(FEATURE_COLUMNS)},
            {"metric": "features_one_hot_encoding", "value": one_hot_shape[1]},
            {"metric": "missing_values", "value": int(cast(int, df.isna().sum().sum()))},
        ],
        dtype=object,
    )
