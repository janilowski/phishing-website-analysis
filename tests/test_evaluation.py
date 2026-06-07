from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier

from phishing_project.data import load_dataset
from phishing_project.evaluation import cross_validation_results, evaluate_holdout
from phishing_project.preprocessing import make_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.split = make_split(load_dataset(PROJECT_ROOT / "PhishingData.arff"))

    def test_cross_validation_returns_dataframe(self) -> None:
        results = cross_validation_results(
            {"baseline": DummyClassifier(strategy="most_frequent")},
            self.split,
        )

        self.assertIsInstance(results, pd.DataFrame)
        self.assertEqual(
            results.columns.tolist(),
            [
                "model",
                "accuracy_mean",
                "accuracy_std",
                "balanced_accuracy_mean",
                "balanced_accuracy_std",
                "macro_f1_mean",
                "macro_f1_std",
            ],
        )

    def test_holdout_tables_keep_export_schema(self) -> None:
        result = evaluate_holdout(
            "baseline",
            DummyClassifier(strategy="most_frequent"),
            self.split,
        )

        self.assertEqual(
            result.metrics.columns.tolist(),
            ["model", "accuracy", "balanced_accuracy", "macro_f1"],
        )
        self.assertEqual(
            result.classification_report.columns.tolist(),
            ["model", "class", "precision", "recall", "f1_score", "support"],
        )
        self.assertEqual(
            result.confusion_matrix.columns.tolist(),
            ["model", "true_class", "predicted_class", "count"],
        )
        self.assertEqual(
            result.confusion_matrix[["true_class", "predicted_class"]]
            .head(3)
            .values.tolist(),
            [
                ["phishing", "phishing"],
                ["phishing", "suspicious"],
                ["phishing", "legitimate"],
            ],
        )
        self.assertEqual(int(result.confusion_matrix["count"].sum()), len(self.split.y_test))


if __name__ == "__main__":
    unittest.main()
