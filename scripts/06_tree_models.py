#!/usr/bin/env python
"""Evaluate tree-based classifiers and export interpretability outputs."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.inspection import PartialDependenceDisplay, permutation_importance

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phishing_project.data import FEATURE_COLUMNS, write_csv  # noqa: E402
from phishing_project.evaluation import (  # noqa: E402
    classification_report_rows,
    confusion_matrix_rows,
    cross_validation_rows,
    test_metric_rows,
)
from phishing_project.modeling import TREE_ASSUMPTION_ROWS, tree_models  # noqa: E402
from phishing_project.preprocessing import RANDOM_STATE, load_dataframe, make_split  # noqa: E402

TABLES = PROJECT_ROOT / "outputs/tables"
FIGURES = PROJECT_ROOT / "outputs/figures"


def main() -> None:
    df = load_dataframe(PROJECT_ROOT / "PhishingData.arff")
    split = make_split(df)
    models = tree_models()

    cv_rows = cross_validation_rows(models, split)
    test_rows = test_metric_rows(models, split)
    report_rows = classification_report_rows(models, split)
    best_model_name = str(test_rows[0]["model"])
    best_model = clone(models[best_model_name]).fit(split.X_train, split.y_train)
    cm_rows = confusion_matrix_rows(best_model_name, models[best_model_name], split)
    importance_rows = feature_importance_rows(best_model_name, best_model)
    permutation_rows = permutation_importance_rows(best_model_name, best_model, split)

    write_csv(TABLES / "tree_model_cv_results.csv", cv_rows)
    write_csv(TABLES / "tree_model_test_results.csv", test_rows)
    write_csv(TABLES / "tree_model_classification_report.csv", report_rows)
    write_csv(TABLES / "tree_model_confusion_matrix.csv", cm_rows)
    write_csv(TABLES / "tree_model_feature_importance.csv", importance_rows)
    write_csv(TABLES / "tree_model_permutation_importance.csv", permutation_rows)
    write_csv(TABLES / "tree_model_assumption_checks.csv", TREE_ASSUMPTION_ROWS)

    plot_model_comparison(test_rows)
    plot_confusion_matrix(cm_rows, best_model_name)
    plot_importance(importance_rows, "tree_feature_importance.svg", "Feature importance")
    plot_importance(permutation_rows, "tree_permutation_importance.svg", "Permutation importance")
    plot_partial_dependence(best_model, [row["feature"] for row in permutation_rows[:3]], split)
    print(f"Best tree model by holdout macro F1: {best_model_name}")


def feature_importance_rows(model_name: str, fitted) -> list[dict[str, object]]:
    importances = fitted.named_steps["model"].feature_importances_
    rows = [
        {
            "model": model_name,
            "feature": feature,
            "importance": round(float(importance), 6),
        }
        for feature, importance in zip(FEATURE_COLUMNS, importances, strict=True)
    ]
    return sorted(rows, key=lambda row: float(row["importance"]), reverse=True)


def permutation_importance_rows(model_name: str, fitted, split) -> list[dict[str, object]]:
    result = permutation_importance(
        fitted,
        split.X_test,
        split.y_test,
        scoring="f1_macro",
        n_repeats=30,
        random_state=RANDOM_STATE,
    )
    rows = [
        {
            "model": model_name,
            "feature": feature,
            "importance": round(float(mean), 6),
            "importance_std": round(float(std), 6),
        }
        for feature, mean, std in zip(
            FEATURE_COLUMNS,
            result.importances_mean,
            result.importances_std,
            strict=True,
        )
    ]
    return sorted(rows, key=lambda row: float(row["importance"]), reverse=True)


def plot_model_comparison(rows: list[dict[str, object]]) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(rows).melt(
        id_vars="model",
        value_vars=["accuracy", "balanced_accuracy", "macro_f1"],
        var_name="metric",
        value_name="value",
    )
    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=data, x="model", y="value", hue="metric")
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0, 1)
    plt.title("Porownanie modeli drzewiastych na zbiorze testowym")
    plt.xlabel("")
    plt.ylabel("Wartosc metryki")
    plt.tight_layout()
    plt.savefig(FIGURES / "tree_model_comparison.svg")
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
    plt.savefig(FIGURES / "tree_best_confusion_matrix.svg")
    plt.close()


def plot_importance(rows: list[dict[str, object]], filename: str, title: str) -> None:
    data = pd.DataFrame(rows).head(9)
    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=data, y="feature", x="importance")
    plt.title(title)
    plt.xlabel("Waznosc")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(FIGURES / filename)
    plt.close()


def plot_partial_dependence(fitted, features: list[str], split) -> None:
    if not features:
        return
    PartialDependenceDisplay.from_estimator(
        fitted,
        split.X_train.astype(float),
        features=features,
        target=-1,
        kind="average",
        grid_resolution=3,
    )
    plt.suptitle("Partial dependence dla klasy phishingowej")
    plt.tight_layout()
    plt.savefig(FIGURES / "tree_pdp.svg")
    plt.close()


if __name__ == "__main__":
    main()
