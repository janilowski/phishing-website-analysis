"""Data loading and validation for the Website Phishing dataset."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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

FEATURE_COLUMNS = [
    "SFH",
    "popUpWindow",
    "SSLfinal_State",
    "Request_URL",
    "URL_of_Anchor",
    "web_traffic",
    "URL_Length",
    "age_of_domain",
    "having_IP_Address",
]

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


@dataclass(frozen=True)
class Dataset:
    """Parsed ARFF data with normalized column names."""

    rows: list[dict[str, int]]
    raw_columns: list[str]
    columns: list[str]

    @property
    def feature_columns(self) -> list[str]:
        return FEATURE_COLUMNS.copy()

    @property
    def target_column(self) -> str:
        return TARGET_COLUMN


def load_dataset(path: str | Path = "PhishingData.arff") -> Dataset:
    """Load the local ARFF file and validate the expected project schema."""

    path = Path(path)
    raw_columns, raw_rows = _parse_arff(path)
    columns = [_normalize_column_name(column) for column in raw_columns]

    rows = [dict(zip(columns, row, strict=True)) for row in raw_rows]
    dataset = Dataset(rows=rows, raw_columns=raw_columns, columns=columns)
    validate_dataset(dataset)
    return dataset


def validate_dataset(dataset: Dataset) -> None:
    """Raise a ValueError if the dataset does not match the expected schema."""

    expected_raw_columns = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]
    expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    if dataset.raw_columns != expected_raw_columns:
        raise ValueError(
            f"Unexpected ARFF columns: {dataset.raw_columns}. Expected: {expected_raw_columns}."
        )

    if dataset.columns != expected_columns:
        raise ValueError(f"Unexpected normalized columns: {dataset.columns}.")

    if len(dataset.rows) != 1353:
        raise ValueError(f"Unexpected row count: {len(dataset.rows)}. Expected: 1353.")

    for row_index, row in enumerate(dataset.rows, start=1):
        for column in expected_columns:
            value = row[column]
            if value not in ALLOWED_VALUES[column]:
                raise ValueError(
                    f"Invalid value {value!r} in row {row_index}, column {column!r}."
                )


def dataset_summary(dataset: Dataset) -> list[dict[str, str | int]]:
    """Return compact summary rows suitable for CSV export."""

    return [
        {"metric": "observations", "value": len(dataset.rows)},
        {"metric": "features", "value": len(FEATURE_COLUMNS)},
        {"metric": "target", "value": TARGET_COLUMN},
        {"metric": "missing_values", "value": 0},
    ]


def class_counts(dataset: Dataset) -> list[dict[str, str | int]]:
    counts = Counter(row[TARGET_COLUMN] for row in dataset.rows)
    return [
        {
            "class_value": class_value,
            "class_name": CLASS_LABELS[class_value],
            "count": counts[class_value],
        }
        for class_value in sorted(CLASS_LABELS)
    ]


def feature_value_counts(dataset: Dataset) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    for column in FEATURE_COLUMNS + [TARGET_COLUMN]:
        counts = Counter(row[column] for row in dataset.rows)
        for value in sorted(ALLOWED_VALUES[column]):
            rows.append(
                {
                    "column": column,
                    "value": value,
                    "count": counts[value],
                }
            )
    return rows


def write_csv(path: str | Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("Cannot write an empty CSV file without field names.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _parse_arff(path: Path) -> tuple[list[str], list[list[int]]]:
    columns: list[str] = []
    rows: list[list[int]] = []
    in_data = False

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue

        lower_line = line.lower()
        if lower_line.startswith("@attribute"):
            parts = line.split(maxsplit=2)
            if len(parts) < 3:
                raise ValueError(f"Invalid ARFF attribute line: {line!r}.")
            columns.append(parts[1].strip("'\""))
        elif lower_line.startswith("@data"):
            in_data = True
        elif in_data:
            values = next(csv.reader([line]))
            rows.append([int(value) for value in values])

    return columns, rows


def _normalize_column_name(column: str) -> str:
    if column == "popUpWidnow":
        return "popUpWindow"
    return column

