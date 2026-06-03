"""Preprocessing utilities shared by model scripts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from phishing_project.data import ALLOWED_VALUES, CLASS_LABELS, FEATURE_COLUMNS, TARGET_COLUMN, load_dataset

RANDOM_STATE = 42
TEST_SIZE = 0.2


@dataclass(frozen=True)
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_dataframe(path: str | Path = "PhishingData.arff") -> pd.DataFrame:
    return pd.DataFrame(load_dataset(path).rows)


def make_split(df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE) -> DataSplit:
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return DataSplit(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def state_preprocessor() -> ColumnTransformer:
    """Keep original integer state codes for models where this is justified."""

    return ColumnTransformer([("state", "passthrough", FEATURE_COLUMNS)])


def one_hot_preprocessor() -> ColumnTransformer:
    """One-hot encode all discrete feature states."""

    categories = [sorted(ALLOWED_VALUES[column]) for column in FEATURE_COLUMNS]
    return ColumnTransformer(
        [
            (
                "one_hot",
                OneHotEncoder(categories=categories, handle_unknown="ignore", sparse_output=False),
                FEATURE_COLUMNS,
            )
        ]
    )


def categorical_code_preprocessor() -> ColumnTransformer:
    """Encode each discrete feature as contiguous codes for categorical models."""

    categories = [sorted(ALLOWED_VALUES[column]) for column in FEATURE_COLUMNS]
    return ColumnTransformer(
        [
            (
                "categorical_codes",
                OrdinalEncoder(categories=categories, dtype=int),
                FEATURE_COLUMNS,
            )
        ]
    )


def split_class_counts(split: DataSplit) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    for subset, y in [("train", split.y_train), ("test", split.y_test)]:
        counts = y.value_counts().reindex(sorted(CLASS_LABELS), fill_value=0)
        for class_value, count in counts.items():
            rows.append(
                {
                    "subset": subset,
                    "class_value": int(class_value),
                    "class_name": CLASS_LABELS[int(class_value)],
                    "count": int(count),
                }
            )
    return rows


def preprocessing_summary(df: pd.DataFrame, split: DataSplit) -> list[dict[str, str | int | float]]:
    state_shape = state_preprocessor().fit_transform(split.X_train).shape
    one_hot_shape = one_hot_preprocessor().fit_transform(split.X_train).shape
    return [
        {"metric": "random_state", "value": RANDOM_STATE},
        {"metric": "test_size", "value": TEST_SIZE},
        {"metric": "observations_total", "value": len(df)},
        {"metric": "observations_train", "value": len(split.X_train)},
        {"metric": "observations_test", "value": len(split.X_test)},
        {"metric": "features_state_encoding", "value": state_shape[1]},
        {"metric": "features_one_hot_encoding", "value": one_hot_shape[1]},
        {"metric": "missing_values", "value": int(df.isna().sum().sum())},
    ]
