#!/usr/bin/env python
"""Generate EDA figures."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from phishing_project.data import CLASS_LABELS, FEATURE_COLUMNS, TARGET_COLUMN, load_dataset  # noqa: E402
from phishing_project.eda import feature_association_matrix  # noqa: E402

FIGURES = PROJECT_ROOT / "outputs/figures"
CLASS_NAMES_PL = {-1: "phishing", 0: "podejrzane", 1: "legalne"}
PALETTE = {-1: "#c44536", 0: "#e0a526", 1: "#31708e"}


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    dataset = load_dataset(PROJECT_ROOT / "PhishingData.arff")
    df = pd.DataFrame(dataset.rows)
    df["class_name"] = df[TARGET_COLUMN].map(CLASS_NAMES_PL)

    plot_class_balance(df)
    plot_feature_distributions(df)
    plot_association_heatmap(dataset)
    print("Wrote EDA figures to outputs/figures")


def plot_class_balance(df: pd.DataFrame) -> None:
    counts = df[TARGET_COLUMN].map(CLASS_NAMES_PL).value_counts().reindex(CLASS_NAMES_PL.values())
    ax = counts.plot(kind="bar", color=[PALETTE[k] for k in sorted(PALETTE)], rot=0, figsize=(7, 4))
    ax.set_title("Liczebnosc klas")
    ax.set_xlabel("Klasa")
    ax.set_ylabel("Liczba obserwacji")
    for i, value in enumerate(counts):
        ax.text(i, value + 12, str(value), ha="center")
    save("class_balance.svg")


def plot_feature_distributions(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for feature, ax in zip(FEATURE_COLUMNS, axes.flat, strict=True):
        sns.countplot(
            data=df,
            x=feature,
            hue=TARGET_COLUMN,
            hue_order=sorted(CLASS_LABELS),
            palette=PALETTE,
            ax=ax,
        )
        ax.set_title(feature)
        ax.set_xlabel("Wartosc cechy")
        ax.set_ylabel("Liczba obserwacji")
        ax.legend_.remove()
    fig.suptitle("Rozklady cech wzgledem klas")
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        [CLASS_NAMES_PL[int(label)] for label in labels],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
    )
    save("feature_distributions_by_class.svg")


def plot_association_heatmap(dataset) -> None:
    matrix = pd.DataFrame(feature_association_matrix(dataset)).pivot(
        index="feature_a",
        columns="feature_b",
        values="cramers_v",
    )
    matrix = matrix.loc[FEATURE_COLUMNS, FEATURE_COLUMNS]
    plt.figure(figsize=(9, 7))
    sns.heatmap(matrix, vmin=0, vmax=1, cmap="Blues", annot=True, fmt=".2f", square=True)
    plt.title("Zaleznosci miedzy cechami: Cramer's V")
    plt.xlabel("")
    plt.ylabel("")
    save("feature_association_heatmap.svg")


def save(filename: str) -> None:
    plt.savefig(FIGURES / filename, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
