"""Shared model evaluation utilities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, Self, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,  # pyright: ignore[reportUnknownVariableType]
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,  # pyright: ignore[reportUnknownVariableType]
)

from phishing_project.data import CLASS_LABELS
from phishing_project.preprocessing import RANDOM_STATE, DataSplit

SCORING: dict[str, str] = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "macro_f1": "f1_macro",
}


class Classifier(Protocol):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> Self: ...

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class HoldoutEvaluation:
    fitted_model: object
    metric_rows: list[dict[str, object]]
    classification_rows: list[dict[str, object]]
    confusion_rows: list[dict[str, object]]


def cross_validation_rows(
    models: Mapping[str, object], split: DataSplit
) -> list[dict[str, object]]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows: list[dict[str, object]] = []
    for name, estimator in models.items():
        scores = cast(
            dict[str, NDArray[np.float64]],
            cast(
                object,
                cross_validate(
                    cast(BaseEstimator, estimator),
                    split.X_train,
                    split.y_train,
                    scoring=SCORING,
                    cv=cv,
                ),
            ),
        )
        row: dict[str, object] = {"model": name}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = round(cast(float, values.mean()), 6)
            row[f"{metric}_std"] = round(cast(float, values.std()), 6)
        rows.append(row)
    return sorted(
        rows,
        key=lambda row: (
            cast(float, row["macro_f1_mean"]),
            cast(float, row["balanced_accuracy_mean"]),
            cast(float, row["accuracy_mean"]),
        ),
        reverse=True,
    )


def evaluate_holdout(
    model_name: str, estimator: object, split: DataSplit
) -> HoldoutEvaluation:
    """Fit the selected model once and evaluate it on the untouched holdout."""

    fitted = cast(Classifier, clone(cast(BaseEstimator, estimator))).fit(
        split.X_train, split.y_train
    )
    prediction = fitted.predict(split.X_test)

    metric_rows: list[dict[str, object]] = [
        {
            "model": model_name,
            "accuracy": round(accuracy_score(split.y_test, prediction), 6),
            "balanced_accuracy": round(balanced_accuracy_score(split.y_test, prediction), 6),
            "macro_f1": round(float(f1_score(split.y_test, prediction, average="macro")), 6),
        }
    ]

    report = cast(
        dict[str, float | dict[str, float]],
        cast(
            object,
            classification_report(
                split.y_test,
                prediction,
                labels=sorted(CLASS_LABELS),
                target_names=[CLASS_LABELS[value] for value in sorted(CLASS_LABELS)],
                output_dict=True,
                zero_division=0,
            ),
        ),
    )
    classification_rows: list[dict[str, object]] = [
        {
            "model": model_name,
            "class": label,
            "precision": round(float(metrics["precision"]), 6),
            "recall": round(float(metrics["recall"]), 6),
            "f1_score": round(float(metrics["f1-score"]), 6),
            "support": int(metrics["support"]),
        }
        for label, metrics in report.items()
        if isinstance(metrics, dict)
    ]

    labels = sorted(CLASS_LABELS)
    matrix = confusion_matrix(split.y_test, prediction, labels=labels)
    confusion_rows: list[dict[str, object]] = []
    for i, true_label in enumerate(labels):
        for j, predicted_label in enumerate(labels):
            confusion_rows.append(
                {
                    "model": model_name,
                    "true_class": CLASS_LABELS[true_label],
                    "predicted_class": CLASS_LABELS[predicted_label],
                    "count": int(cast(int, matrix[i, j])),
                }
            )

    return HoldoutEvaluation(
        fitted_model=fitted,
        metric_rows=metric_rows,
        classification_rows=classification_rows,
        confusion_rows=confusion_rows,
    )
