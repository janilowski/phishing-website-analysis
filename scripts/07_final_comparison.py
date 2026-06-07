#!/usr/bin/env python
"""Combine all model results and export final comparison outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.inspection import PartialDependenceDisplay, permutation_importance

from phishing_project.data import FEATURE_COLUMNS, load_dataset, write_csv
from phishing_project.evaluation import evaluate_holdout
from phishing_project.modeling import first_stage_models, tree_models
from phishing_project.plots import CV_METRICS, plot_confusion_matrix, plot_model_comparison
from phishing_project.preprocessing import RANDOM_STATE, make_split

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
    ).sort_values(
        ["macro_f1_mean", "balanced_accuracy_mean", "accuracy_mean"],
        ascending=False,
    )

    write_csv(TABLES / "model_cv_results.csv", cv)

    best_model_name = str(cv.iloc[0]["model"])
    models = {**first_stage_models(), **tree_models()}
    split = make_split(load_dataset(PROJECT_ROOT / "PhishingData.arff"))
    holdout = evaluate_holdout(best_model_name, models[best_model_name], split)

    write_csv(TABLES / "model_test_results.csv", pd.DataFrame(holdout.metric_rows))
    write_csv(
        TABLES / "best_model_classification_report.csv",
        pd.DataFrame(holdout.classification_rows),
    )
    write_csv(
        TABLES / "best_model_confusion_matrix.csv",
        pd.DataFrame(holdout.confusion_rows),
    )

    plot_model_comparison(
        cv,
        FIGURES / "model_comparison.svg",
        "Porownanie wszystkich modeli w walidacji krzyzowej",
        figsize=(12, 5.5),
        label_rotation=35,
        metrics=CV_METRICS,
    )
    plot_confusion_matrix(
        holdout.confusion_rows,
        best_model_name,
        FIGURES / "best_model_confusion_matrix.svg",
    )

    if hasattr(holdout.fitted_model, "feature_importances_"):
        importance_rows = feature_importance_rows(best_model_name, holdout.fitted_model)
        permutation_rows = permutation_importance_rows(
            best_model_name,
            holdout.fitted_model,
            split,
        )
        write_csv(TABLES / "tree_model_feature_importance.csv", pd.DataFrame(importance_rows))
        write_csv(
            TABLES / "tree_model_permutation_importance.csv",
            pd.DataFrame(permutation_rows),
        )
        plot_importance(importance_rows, "tree_feature_importance.svg", "Feature importance")
        plot_importance(
            permutation_rows,
            "tree_permutation_importance.svg",
            "Permutation importance",
        )
        plot_partial_dependence(
            holdout.fitted_model,
            [row["feature"] for row in permutation_rows[:3]],
            split,
        )

    print(f"Best overall model by cross-validation macro F1: {best_model_name}")


def feature_importance_rows(model_name: str, fitted) -> list[dict[str, object]]:
    rows = [
        {
            "model": model_name,
            "feature": feature,
            "importance": round(float(importance), 6),
        }
        for feature, importance in zip(
            FEATURE_COLUMNS,
            fitted.feature_importances_,
            strict=True,
        )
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
