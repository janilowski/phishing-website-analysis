#!/usr/bin/env python
"""Evaluate baselines, logistic regression and classical classifiers."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phishing_project.data import write_csv  # noqa: E402
from phishing_project.evaluation import (  # noqa: E402
    classification_report_rows,
    confusion_matrix_rows,
    cross_validation_rows,
    test_metric_rows,
)
from phishing_project.modeling import ASSUMPTION_ROWS, first_stage_models  # noqa: E402
from phishing_project.preprocessing import load_dataframe, make_split  # noqa: E402

TABLES = PROJECT_ROOT / "outputs/tables"
FIGURES = PROJECT_ROOT / "outputs/figures"


def main() -> None:
    df = load_dataframe(PROJECT_ROOT / "PhishingData.arff")
    split = make_split(df)
    models = first_stage_models()

    cv_rows = cross_validation_rows(models, split)
    test_rows = test_metric_rows(models, split)
    report_rows = classification_report_rows(models, split)
    best_model_name = cv_rows[0]["model"]
    cm_rows = confusion_matrix_rows(best_model_name, models[str(best_model_name)], split)

    write_csv(TABLES / "first_model_cv_results.csv", cv_rows)
    write_csv(TABLES / "first_model_test_results.csv", test_rows)
    write_csv(TABLES / "first_model_classification_report.csv", report_rows)
    write_csv(TABLES / "first_model_confusion_matrix.csv", cm_rows)
    write_csv(TABLES / "first_model_assumption_checks.csv", ASSUMPTION_ROWS)

    plot_model_comparison(test_rows)
    plot_confusion_matrix(cm_rows, str(best_model_name))
    print(f"Best first-stage model by cross-validation macro F1: {best_model_name}")


def plot_model_comparison(rows: list[dict[str, object]]) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(rows).melt(
        id_vars="model",
        value_vars=["accuracy", "balanced_accuracy", "macro_f1"],
        var_name="metric",
        value_name="value",
    )
    plt.figure(figsize=(10, 5))
    sns.barplot(data=data, x="model", y="value", hue="metric")
    plt.xticks(rotation=35, ha="right")
    plt.ylim(0, 1)
    plt.title("Porownanie pierwszych modeli na zbiorze testowym")
    plt.xlabel("")
    plt.ylabel("Wartosc metryki")
    plt.tight_layout()
    plt.savefig(FIGURES / "first_model_comparison.svg")
    plt.close()


def plot_confusion_matrix(rows: list[dict[str, object]], model_name: str) -> None:
    matrix = pd.DataFrame(rows).pivot(index="true_class", columns="predicted_class", values="count")
    order = ["phishing", "suspicious", "legitimate"]
    matrix = matrix.loc[order, order]
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Macierz pomylek: {model_name}")
    plt.xlabel("Predykcja")
    plt.ylabel("Klasa prawdziwa")
    plt.tight_layout()
    plt.savefig(FIGURES / "first_best_confusion_matrix.svg")
    plt.close()


if __name__ == "__main__":
    main()
