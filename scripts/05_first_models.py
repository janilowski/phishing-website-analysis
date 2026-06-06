#!/usr/bin/env python
"""Evaluate baselines, logistic regression and classical classifiers."""

from __future__ import annotations

from pathlib import Path

from phishing_project.data import write_csv
from phishing_project.evaluation import (
    classification_report_rows,
    confusion_matrix_rows,
    cross_validation_rows,
    test_metric_rows,
)
from phishing_project.modeling import first_stage_models
from phishing_project.plots import plot_confusion_matrix, plot_model_comparison
from phishing_project.preprocessing import load_dataframe, make_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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

    plot_model_comparison(
        test_rows,
        FIGURES / "first_model_comparison.svg",
        "Porownanie pierwszych modeli na zbiorze testowym",
        figsize=(10, 5),
        label_rotation=35,
    )
    plot_confusion_matrix(
        cm_rows,
        str(best_model_name),
        FIGURES / "first_best_confusion_matrix.svg",
    )
    print(f"Best first-stage model by cross-validation macro F1: {best_model_name}")


if __name__ == "__main__":
    main()
