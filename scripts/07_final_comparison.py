#!/usr/bin/env python
"""Combine all model results and export final comparison outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from phishing_project.data import write_csv
from phishing_project.evaluation import confusion_matrix_rows
from phishing_project.modeling import first_stage_models, tree_models
from phishing_project.plots import plot_confusion_matrix, plot_model_comparison
from phishing_project.preprocessing import load_dataframe, make_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES = PROJECT_ROOT / "outputs/tables"
FIGURES = PROJECT_ROOT / "outputs/figures"


def main() -> None:
    cv = pd.concat(
        [
            pd.read_csv(TABLES / "first_model_cv_results.csv"),
            pd.read_csv(TABLES / "tree_model_cv_results.csv"),
        ],
        ignore_index=True,
    ).sort_values("macro_f1_mean", ascending=False)
    test = pd.concat(
        [
            pd.read_csv(TABLES / "first_model_test_results.csv"),
            pd.read_csv(TABLES / "tree_model_test_results.csv"),
        ],
        ignore_index=True,
    ).sort_values(["macro_f1", "balanced_accuracy", "accuracy"], ascending=False)

    write_csv(TABLES / "model_cv_results.csv", cv.to_dict("records"))
    write_csv(TABLES / "model_test_results.csv", test.to_dict("records"))

    best_model_name = str(test.iloc[0]["model"])
    models = {**first_stage_models(), **tree_models()}
    split = make_split(load_dataframe(PROJECT_ROOT / "PhishingData.arff"))
    cm_rows = confusion_matrix_rows(best_model_name, models[best_model_name], split)
    write_csv(TABLES / "best_model_confusion_matrix.csv", cm_rows)

    plot_model_comparison(
        test,
        FIGURES / "model_comparison.svg",
        "Porownanie wszystkich modeli na zbiorze testowym",
        figsize=(12, 5.5),
        label_rotation=35,
    )
    plot_confusion_matrix(
        cm_rows,
        best_model_name,
        FIGURES / "best_model_confusion_matrix.svg",
    )
    print(f"Best overall model by holdout macro F1: {best_model_name}")


if __name__ == "__main__":
    main()
