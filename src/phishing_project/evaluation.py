"""Shared model evaluation utilities."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from phishing_project.data import CLASS_LABELS
from phishing_project.preprocessing import RANDOM_STATE

SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "macro_f1": "f1_macro",
}


def cross_validation_rows(models: Mapping[str, object], split) -> list[dict[str, object]]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows: list[dict[str, object]] = []
    for name, estimator in models.items():
        scores = cross_validate(estimator, split.X_train, split.y_train, scoring=SCORING, cv=cv)
        row: dict[str, object] = {"model": name}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = round(float(values.mean()), 6)
            row[f"{metric}_std"] = round(float(values.std()), 6)
        rows.append(row)
    return sorted(rows, key=lambda row: float(row["macro_f1_mean"]), reverse=True)


def test_metric_rows(models: Mapping[str, object], split) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name, estimator in models.items():
        fitted = clone(estimator).fit(split.X_train, split.y_train)
        prediction = fitted.predict(split.X_test)
        rows.append(
            {
                "model": name,
                "accuracy": round(accuracy_score(split.y_test, prediction), 6),
                "balanced_accuracy": round(balanced_accuracy_score(split.y_test, prediction), 6),
                "macro_f1": round(f1_score(split.y_test, prediction, average="macro"), 6),
            }
        )
    return sorted(rows, key=lambda row: float(row["macro_f1"]), reverse=True)


def classification_report_rows(models: Mapping[str, object], split) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name, estimator in models.items():
        fitted = clone(estimator).fit(split.X_train, split.y_train)
        prediction = fitted.predict(split.X_test)
        report = classification_report(
            split.y_test,
            prediction,
            labels=sorted(CLASS_LABELS),
            target_names=[CLASS_LABELS[value] for value in sorted(CLASS_LABELS)],
            output_dict=True,
            zero_division=0,
        )
        for label, metrics in report.items():
            if isinstance(metrics, dict):
                rows.append(
                    {
                        "model": name,
                        "class": label,
                        "precision": round(float(metrics["precision"]), 6),
                        "recall": round(float(metrics["recall"]), 6),
                        "f1_score": round(float(metrics["f1-score"]), 6),
                        "support": int(metrics["support"]),
                    }
                )
    return rows


def confusion_matrix_rows(model_name: str, estimator, split) -> list[dict[str, object]]:
    fitted = clone(estimator).fit(split.X_train, split.y_train)
    prediction = fitted.predict(split.X_test)
    labels = sorted(CLASS_LABELS)
    matrix = confusion_matrix(split.y_test, prediction, labels=labels)
    rows: list[dict[str, object]] = []
    for i, true_label in enumerate(labels):
        for j, predicted_label in enumerate(labels):
            rows.append(
                {
                    "model": model_name,
                    "true_class": CLASS_LABELS[true_label],
                    "predicted_class": CLASS_LABELS[predicted_label],
                    "count": int(matrix[i, j]),
                }
            )
    return rows

