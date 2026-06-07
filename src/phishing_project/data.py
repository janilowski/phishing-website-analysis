"""Data loading and validation for the Website Phishing dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy.io import arff

COLUMN_RENAMES = {"popUpWidnow": "popUpWindow"}

RAW_FEATURE_COLUMNS = [
    "SFH",
    "popUpWidnow",
    "SSLfinal_State",
    "Request_URL",
    "URL_of_Anchor",
    "web_traffic",
    "URL_Length",
    "age_of_domain",
    "having_IP_Address",
]

FEATURE_COLUMNS = [COLUMN_RENAMES.get(column, column) for column in RAW_FEATURE_COLUMNS]

TARGET_COLUMN = "Result"

CLASS_LABELS = {
    -1: "phishing",
    0: "suspicious",
    1: "legitimate",
}

ALLOWED_VALUES = {
    "SFH": {-1, 0, 1},
    "popUpWindow": {-1, 0, 1},
    "SSLfinal_State": {-1, 0, 1},
    "Request_URL": {-1, 0, 1},
    "URL_of_Anchor": {-1, 0, 1},
    "web_traffic": {-1, 0, 1},
    "URL_Length": {-1, 0, 1},
    "age_of_domain": {-1, 1},
    "having_IP_Address": {0, 1},
    TARGET_COLUMN: {-1, 0, 1},
}


def load_dataset(path: str | Path = "PhishingData.arff") -> pd.DataFrame:
    """Load the local ARFF file and validate the expected project schema."""

    raw_data, metadata = arff.loadarff(Path(path))
    expected_raw_columns = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]
    if metadata.names() != expected_raw_columns:
        raise ValueError(
            f"Unexpected ARFF columns: {metadata.names()}. Expected: {expected_raw_columns}."
        )

    data = pd.DataFrame(raw_data).rename(columns=COLUMN_RENAMES)
    if data.isna().any().any():
        raise ValueError("The dataset contains missing values.")

    data = data.astype(int)
    validate_dataset(data)
    return data


def validate_dataset(data: pd.DataFrame) -> None:
    """Raise a ValueError if the dataset does not match the expected schema."""

    expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    if data.columns.tolist() != expected_columns:
        raise ValueError(f"Unexpected normalized columns: {data.columns.tolist()}.")

    if len(data) != 1353:
        raise ValueError(f"Unexpected row count: {len(data)}. Expected: 1353.")

    if data.isna().any().any():
        raise ValueError("The dataset contains missing values.")

    for column in expected_columns:
        invalid = ~data[column].isin(ALLOWED_VALUES[column])
        if invalid.any():
            row_index = int(invalid.reset_index(drop=True).idxmax()) + 1
            value = data.loc[invalid, column].iloc[0]
            if hasattr(value, "item"):
                value = value.item()
            raise ValueError(f"Invalid value {value!r} in row {row_index}, column {column!r}.")


def dataset_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Return compact summary rows suitable for CSV export."""

    return pd.DataFrame(
        [
            {"metric": "observations", "value": len(data)},
            {"metric": "features", "value": len(FEATURE_COLUMNS)},
            {"metric": "target", "value": TARGET_COLUMN},
            {"metric": "missing_values", "value": int(data.isna().sum().sum())},
        ]
    )


def class_counts(data: pd.DataFrame) -> pd.DataFrame:
    labels = sorted(CLASS_LABELS)
    counts = data[TARGET_COLUMN].value_counts().reindex(labels, fill_value=0)
    return pd.DataFrame(
        {
            "class_value": labels,
            "class_name": [CLASS_LABELS[value] for value in labels],
            "count": counts.to_numpy(),
        }
    )


def feature_value_counts(data: pd.DataFrame) -> pd.DataFrame:
    tables = []
    for column in FEATURE_COLUMNS + [TARGET_COLUMN]:
        values = sorted(ALLOWED_VALUES[column])
        counts = data[column].value_counts().reindex(values, fill_value=0)
        tables.append(
            pd.DataFrame(
                {
                    "column": column,
                    "value": values,
                    "count": counts.to_numpy(),
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


def write_csv(path: str | Path, data: pd.DataFrame) -> None:
    if data.empty:
        raise ValueError("Cannot write an empty CSV file without field names.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False, lineterminator="\r\n")
