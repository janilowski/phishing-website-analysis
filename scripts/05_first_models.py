#!/usr/bin/env python
"""Evaluate baselines, logistic regression and classical classifiers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from phishing_project.data import load_dataset, write_csv
from phishing_project.evaluation import cross_validation_rows
from phishing_project.modeling import first_stage_models
from phishing_project.plots import CV_METRICS, plot_model_comparison
from phishing_project.preprocessing import make_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES = PROJECT_ROOT / "outputs/tables"
FIGURES = PROJECT_ROOT / "outputs/figures"


def main() -> None:
    df = load_dataset(PROJECT_ROOT / "PhishingData.arff")
    split = make_split(df)
    models = first_stage_models()

    cv_rows = cross_validation_rows(models, split)
    best_model_name = cv_rows[0]["model"]

    write_csv(TABLES / "first_model_cv_results.csv", pd.DataFrame(cv_rows))

    plot_model_comparison(
        cv_rows,
        FIGURES / "first_model_comparison.svg",
        "Porownanie pierwszych modeli w walidacji krzyzowej",
        figsize=(10, 5),
        label_rotation=35,
        metrics=CV_METRICS,
    )
    print(f"Best first-stage model by cross-validation macro F1: {best_model_name}")


if __name__ == "__main__":
    main()
