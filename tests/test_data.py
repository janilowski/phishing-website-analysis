from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from phishing_project.data import (
    CLASS_LABELS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    class_counts,
    load_dataset,
    validate_dataset,
)
from phishing_project.preprocessing import make_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_dataset(PROJECT_ROOT / "PhishingData.arff")

    def test_loads_expected_dataframe(self) -> None:
        self.assertIsInstance(self.data, pd.DataFrame)
        self.assertEqual(self.data.shape, (1353, 10))
        self.assertEqual(self.data.columns.tolist(), FEATURE_COLUMNS + [TARGET_COLUMN])
        self.assertTrue(all(pd.api.types.is_integer_dtype(dtype) for dtype in self.data.dtypes))
        self.assertEqual(int(self.data.isna().sum().sum()), 0)

    def test_arff_uses_correct_popup_window_name(self) -> None:
        header = (PROJECT_ROOT / "PhishingData.arff").read_text().split("@data", maxsplit=1)[0]
        self.assertIn("@attribute popUpWindow {-1,0,1}", header)
        self.assertNotIn("popUpWidnow", header)

    def test_class_counts_match_source_file(self) -> None:
        actual = class_counts(self.data).set_index("class_value")["count"].to_dict()
        self.assertEqual(actual, {-1: 702, 0: 103, 1: 548})
        self.assertEqual(set(actual), set(CLASS_LABELS))

    def test_split_is_deterministic_and_stratified(self) -> None:
        first = make_split(self.data)
        second = make_split(self.data)

        self.assertEqual(first.X_train.index.tolist(), second.X_train.index.tolist())
        self.assertEqual(first.X_test.index.tolist(), second.X_test.index.tolist())
        self.assertEqual(first.y_train.value_counts().to_dict(), {-1: 562, 1: 438, 0: 82})
        self.assertEqual(first.y_test.value_counts().to_dict(), {-1: 140, 1: 110, 0: 21})

    def test_rejects_wrong_columns(self) -> None:
        invalid = self.data.rename(columns={"SFH": "wrong"})
        with self.assertRaisesRegex(ValueError, "Unexpected normalized columns"):
            validate_dataset(invalid)

    def test_rejects_wrong_row_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unexpected row count"):
            validate_dataset(self.data.iloc[:-1])

    def test_rejects_missing_value(self) -> None:
        invalid = self.data.copy()
        invalid.loc[0, "SFH"] = pd.NA
        with self.assertRaisesRegex(ValueError, "missing values"):
            validate_dataset(invalid)

    def test_rejects_value_outside_schema(self) -> None:
        invalid = self.data.copy()
        invalid.loc[0, "SFH"] = 2
        with self.assertRaisesRegex(ValueError, "Invalid value 2"):
            validate_dataset(invalid)


if __name__ == "__main__":
    unittest.main()
