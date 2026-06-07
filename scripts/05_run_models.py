#!/usr/bin/env python
"""Evaluate all models and export final comparison outputs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NotRequired, Protocol, TypedDict, cast

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.inspection import (
    PartialDependenceDisplay,
    permutation_importance,  # pyright: ignore[reportUnknownVariableType]
)

from phishing_project.data import FEATURE_COLUMNS, load_dataset, write_csv
from phishing_project.evaluation import cross_validation_rows, evaluate_holdout
from phishing_project.modeling import first_stage_models, tree_models
from phishing_project.plots import CV_METRICS, plot_confusion_matrix, plot_model_comparison
from phishing_project.preprocessing import RANDOM_STATE, DataSplit, make_split

# Plotting APIs intentionally return artists, and their third-party stubs expose
# partially unknown **kwargs.
# pyright: reportUnknownMemberType=false, reportUnusedCallResult=false

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES = PROJECT_ROOT / "outputs/tables"
FIGURES = PROJECT_ROOT / "outputs/figures"
SORT_COLUMNS = ["macro_f1_mean", "balanced_accuracy_mean", "accuracy_mean"]


class ImportanceRow(TypedDict):
    model: str
    feature: str
    importance: float
    importance_std: NotRequired[float]


class FeatureImportanceModel(Protocol):
    feature_importances_: Sequence[float]


class PermutationResult(Protocol):
    importances_mean: Sequence[float]
    importances_std: Sequence[float]


def main() -> None:
    split = make_split(load_dataset(PROJECT_ROOT / "PhishingData.arff"))
    first_models = first_stage_models()
    trees = tree_models()

    first_cv = pd.DataFrame(cross_validation_rows(first_models, split))
    tree_cv = pd.DataFrame(cross_validation_rows(trees, split))
    cv = pd.concat([first_cv, tree_cv], ignore_index=True).sort_values(
        SORT_COLUMNS,
        ascending=False,
        ignore_index=True,
    )

    write_csv(TABLES / "model_cv_results.csv", cv)
    plot_cv_comparisons(first_cv, tree_cv, cv)

    best_model_name = cast(str, cv.iloc[0]["model"])
    models = {**first_models, **trees}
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
    plot_confusion_matrix(
        holdout.confusion_rows,
        best_model_name,
        FIGURES / "best_model_confusion_matrix.svg",
    )

    if hasattr(holdout.fitted_model, "feature_importances_"):
        export_tree_interpretability(
            best_model_name, cast(BaseEstimator, holdout.fitted_model), split
        )

    print(f"Best first-stage model by cross-validation macro F1: {first_cv.iloc[0]['model']}")
    print(f"Best tree model by cross-validation macro F1: {tree_cv.iloc[0]['model']}")
    print(f"Best overall model by cross-validation macro F1: {best_model_name}")


def plot_cv_comparisons(
    first_cv: pd.DataFrame,
    tree_cv: pd.DataFrame,
    cv: pd.DataFrame,
) -> None:
    plot_model_comparison(
        first_cv,
        FIGURES / "first_model_comparison.svg",
        "Porownanie pierwszych modeli w walidacji krzyzowej",
        figsize=(10, 5),
        label_rotation=35,
        metrics=CV_METRICS,
    )
    plot_model_comparison(
        tree_cv,
        FIGURES / "tree_model_comparison.svg",
        "Porownanie modeli drzewiastych w walidacji krzyzowej",
        figsize=(8, 4.5),
        label_rotation=25,
        metrics=CV_METRICS,
    )
    plot_model_comparison(
        cv,
        FIGURES / "model_comparison.svg",
        "Porownanie wszystkich modeli w walidacji krzyzowej",
        figsize=(12, 5.5),
        label_rotation=35,
        metrics=CV_METRICS,
    )


def export_tree_interpretability(
    model_name: str, fitted: BaseEstimator, split: DataSplit
) -> None:
    importance_rows = feature_importance_rows(model_name, fitted)
    permutation_rows = permutation_importance_rows(model_name, fitted, split)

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
        fitted,
        [row["feature"] for row in permutation_rows[:3]],
        split,
    )


def feature_importance_rows(
    model_name: str, fitted: BaseEstimator
) -> list[ImportanceRow]:
    rows: list[ImportanceRow] = [
        {
            "model": model_name,
            "feature": feature,
            "importance": round(float(importance), 6),
        }
        for feature, importance in zip(
            FEATURE_COLUMNS,
            cast(FeatureImportanceModel, cast(object, fitted)).feature_importances_,
            strict=True,
        )
    ]
    return sorted(rows, key=lambda row: float(row["importance"]), reverse=True)


def permutation_importance_rows(
    model_name: str, fitted: BaseEstimator, split: DataSplit
) -> list[ImportanceRow]:
    result = cast(
        PermutationResult,
        cast(
            object,
            permutation_importance(
                fitted,
                split.X_test,
                split.y_test,
                scoring="f1_macro",
                n_repeats=30,
                random_state=RANDOM_STATE,
            ),
        ),
    )
    rows: list[ImportanceRow] = [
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


def plot_importance(rows: list[ImportanceRow], filename: str, title: str) -> None:
    data = pd.DataFrame(rows).head(9)
    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=data, y="feature", x="importance")
    plt.title(title)
    plt.xlabel("Waznosc")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(FIGURES / filename)
    plt.close()


def plot_partial_dependence(
    fitted: BaseEstimator, features: list[str], split: DataSplit
) -> None:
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
