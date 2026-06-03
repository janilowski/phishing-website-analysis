#!/usr/bin/env python
"""Combine all model results and export final comparison outputs."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phishing_project.data import write_csv  # noqa: E402
from phishing_project.evaluation import confusion_matrix_rows  # noqa: E402
from phishing_project.modeling import first_stage_models, tree_models  # noqa: E402
from phishing_project.preprocessing import load_dataframe, make_split  # noqa: E402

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

    plot_model_comparison(test)
    plot_confusion_matrix(cm_rows, best_model_name)
    print(f"Best overall model by holdout macro F1: {best_model_name}")


def plot_model_comparison(test: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = test.melt(
        id_vars="model",
        value_vars=["accuracy", "balanced_accuracy", "macro_f1"],
        var_name="metric",
        value_name="value",
    )
    plt.figure(figsize=(12, 5.5))
    sns.barplot(data=data, x="model", y="value", hue="metric")
    plt.xticks(rotation=35, ha="right")
    plt.ylim(0, 1)
    plt.title("Porownanie wszystkich modeli na zbiorze testowym")
    plt.xlabel("")
    plt.ylabel("Wartosc metryki")
    plt.tight_layout()
    plt.savefig(FIGURES / "model_comparison.svg")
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
    plt.savefig(FIGURES / "best_model_confusion_matrix.svg")
    plt.close()


if __name__ == "__main__":
    main()
