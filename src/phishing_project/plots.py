"""Shared plotting utilities for model evaluation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

HOLDOUT_METRICS = ("accuracy", "balanced_accuracy", "macro_f1")
CV_METRICS = ("accuracy_mean", "balanced_accuracy_mean", "macro_f1_mean")
CLASS_ORDER = ["phishing", "suspicious", "legitimate"]


def plot_model_comparison(
    rows: pd.DataFrame | Iterable[dict[str, object]],
    output_path: str | Path,
    title: str,
    figsize: tuple[float, float],
    label_rotation: float,
    metrics: Sequence[str] = HOLDOUT_METRICS,
) -> None:
    """Plot selected metrics for a collection of models."""

    data = pd.DataFrame(rows).melt(
        id_vars="model",
        value_vars=metrics,
        var_name="metric",
        value_name="value",
    )
    data["metric"] = data["metric"].str.removesuffix("_mean")
    plt.figure(figsize=figsize)
    sns.barplot(data=data, x="model", y="value", hue="metric")
    plt.xticks(rotation=label_rotation, ha="right")
    plt.ylim(0, 1)
    plt.title(title)
    plt.xlabel("")
    plt.ylabel("Wartosc metryki")
    _save(output_path)


def plot_confusion_matrix(
    rows: Iterable[dict[str, object]],
    model_name: str,
    output_path: str | Path,
) -> None:
    """Plot a confusion matrix exported by the evaluation module."""

    counts = {
        (str(row["true_class"]), str(row["predicted_class"])): int(row["count"])
        for row in rows
    }
    matrix = np.array(
        [
            [counts[(true_class, predicted_class)] for predicted_class in CLASS_ORDER]
            for true_class in CLASS_ORDER
        ]
    )

    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=CLASS_ORDER)
    display.plot(cmap="Blues", colorbar=False)
    display.ax_.set_title(f"Macierz pomylek: {model_name}")
    display.ax_.set_xlabel("Predykcja")
    display.ax_.set_ylabel("Klasa prawdziwa")
    display.figure_.set_size_inches(5.5, 4.5)
    _save(output_path)


def _save(output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
