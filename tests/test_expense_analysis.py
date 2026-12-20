"""
Tests for expense_analysis.py - normal cases and boundary cases.

Run from the project root:
    python -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from expense_analysis import (  # noqa: E402
    category_totals,
    clean_data,
    data_quality_report,
    load_data,
    plot_category_totals,
    run,
    summary_stats,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET = os.path.join(ROOT, "data", "expenses.csv")


def make_df(rows):
    """Build a raw (all-text) DataFrame like load_data() returns."""
    cols = ["date", "category", "description", "amount", "payment_method"]
    return pd.DataFrame(rows, columns=cols, dtype="object")


# --------------------------------------------------------------------------- #
# Normal cases - the real dataset
# --------------------------------------------------------------------------- #
class TestNormalCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_data(DATASET)
        cls.clean = clean_data(cls.raw)
        cls.totals = category_totals(cls.clean)

    def test_dataset_meets_requirements(self):
        """At least 12 records, with missing values and duplicates."""
        self.assertGreaterEqual(len(self.raw), 12)
        self.assertGreater(self.raw.isna().sum().sum(), 0)
        self.assertGreater(self.raw.duplicated().sum(), 0)

    def test_quality_report(self):
        r = data_quality_report(self.raw)
        self.assertEqual(r["rows"], 20)
        self.assertEqual(r["exact_duplicates"], 2)
        self.assertEqual(r["non_numeric_amounts"], 1)
        self.assertEqual(r["negative_amounts"], 1)

    def test_no_missing_values_after_cleaning(self):
        self.assertEqual(int(self.clean.isna().sum().sum()), 0)

    def test_no_duplicates_after_cleaning(self):
        self.assertEqual(int(self.clean.duplicated().sum()), 0)

    def test_case_variant_duplicate_removed(self):
        """'food' and 'Food' versions of the same entry count as one."""
        groceries = self.clean[self.clean["description"] == "Weekly groceries"]
        self.assertEqual(len(groceries), 1)

    def test_categories_standardised(self):
        self.assertEqual(
            sorted(self.clean["category"].unique()),
            ["Entertainment", "Food", "Health", "Shopping",
             "Transport", "Uncategorized", "Utilities"],
        )

    def test_amounts_are_positive_numbers(self):
        self.assertTrue(pd.api.types.is_float_dtype(self.clean["amount"]))
        self.assertTrue((self.clean["amount"] > 0).all())

    def test_row_with_missing_date_dropped(self):
        self.assertNotIn("Coffee with friends", self.clean["description"].tolist())
        self.assertEqual(len(self.clean), 16)

    def test_imputation_uses_category_median(self):
        # Health valid amounts: 420.75, 1200 -> median 810.375 -> 810.38
        row = self.clean[self.clean["description"] == "Doctor consultation"].iloc[0]
        self.assertAlmostEqual(row["amount"], 810.38, places=2)
        self.assertTrue(row["amount_imputed"])

    def test_category_totals_match_hand_calculation(self):
        t = dict(zip(self.totals["category"], self.totals["total"]))
        self.assertAlmostEqual(t["Transport"], 500 + 760 + 2000)
        self.assertAlmostEqual(t["Food"], 1250.50 + 890 + 980)
        self.assertAlmostEqual(t["Utilities"], 1830 + 999)

    def test_totals_sum_equals_clean_sum(self):
        self.assertAlmostEqual(self.totals["total"].sum(), self.clean["amount"].sum(), places=2)

    def test_totals_sorted_descending(self):
        self.assertTrue(self.totals["total"].is_monotonic_decreasing)

    def test_summary_stats_match_numpy(self):
        s = summary_stats(self.clean)
        a = self.clean["amount"].to_numpy()
        self.assertEqual(s["count"], 16)
        self.assertAlmostEqual(s["mean"], round(np.mean(a), 2))
        self.assertAlmostEqual(s["median"], round(np.median(a), 2))

    def test_full_pipeline_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run(DATASET, tmp)
            for name in ("clean.csv", "category_totals.csv", "category_totals.png"):
                path = os.path.join(tmp, name)
                self.assertTrue(os.path.exists(path), name)
                self.assertGreater(os.path.getsize(path), 0, name)
            reloaded = pd.read_csv(os.path.join(tmp, "clean.csv"))
            self.assertEqual(len(reloaded), 16)


# --------------------------------------------------------------------------- #
# Boundary cases
# --------------------------------------------------------------------------- #
class TestBoundaryCases(unittest.TestCase):
    def test_empty_dataframe(self):
        clean = clean_data(make_df([]))
        self.assertTrue(clean.empty)
        self.assertTrue(category_totals(clean).empty)
        self.assertEqual(summary_stats(clean)["count"], 0)

    def test_empty_dataframe_chart_still_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = plot_category_totals(category_totals(clean_data(make_df([]))),
                                        os.path.join(tmp, "empty.png"))
            self.assertTrue(os.path.exists(path))

    def test_single_record(self):
        clean = clean_data(make_df([["2026-01-01", "Food", "Lunch", "100", "Cash"]]))
        self.assertEqual(len(clean), 1)
        s = summary_stats(clean)
        self.assertEqual(s["total"], 100.0)
        self.assertEqual(s["std"], 0.0)  # std of one value is defined as 0 here

    def test_all_rows_duplicates(self):
        row = ["2026-01-01", "Food", "Lunch", "100", "Cash"]
        clean = clean_data(make_df([row] * 5))
        self.assertEqual(len(clean), 1)

    def test_zero_amount_kept(self):
        """0 is a valid (free) expense, not missing."""
        clean = clean_data(make_df([["2026-01-01", "Food", "Free sample", "0", "Cash"]]))
        self.assertEqual(clean["amount"].iloc[0], 0.0)
        self.assertFalse(clean["amount_imputed"].iloc[0])

    def test_negative_and_text_amounts_imputed(self):
        clean = clean_data(make_df([
            ["2026-01-01", "Food", "A", "100", "Cash"],
            ["2026-01-02", "Food", "B", "300", "Cash"],
            ["2026-01-03", "Food", "C", "-50", "Cash"],
            ["2026-01-04", "Food", "D", "twelve", "Cash"],
        ]))
        self.assertEqual(clean.loc[clean["description"] == "C", "amount"].iloc[0], 200.0)
        self.assertEqual(clean.loc[clean["description"] == "D", "amount"].iloc[0], 200.0)

    def test_category_with_no_valid_amount_uses_overall_median(self):
        clean = clean_data(make_df([
            ["2026-01-01", "Food", "A", "100", "Cash"],
            ["2026-01-02", "Food", "B", "300", "Cash"],
            ["2026-01-03", "Travel", "C", "", "Card"],
        ]))
        self.assertEqual(clean.loc[clean["category"] == "Travel", "amount"].iloc[0], 200.0)

    def test_all_amounts_missing_drops_rows(self):
        clean = clean_data(make_df([
            ["2026-01-01", "Food", "A", "", "Cash"],
            ["2026-01-02", "Food", "B", "n/a", "Cash"],
        ]))
        self.assertTrue(clean.empty)

    def test_invalid_date_dropped(self):
        clean = clean_data(make_df([
            ["2026-13-45", "Food", "Bad date", "100", "Cash"],
            ["2026-01-01", "Food", "Good date", "100", "Cash"],
        ]))
        self.assertEqual(clean["description"].tolist(), ["Good date"])

    def test_whitespace_only_values_treated_as_missing(self):
        clean = clean_data(make_df([["2026-01-01", "   ", "X", "50", "  "]]))
        self.assertEqual(clean["category"].iloc[0], "Uncategorized")
        self.assertEqual(clean["payment_method"].iloc[0], "Unknown")

    def test_very_large_amount(self):
        clean = clean_data(make_df([["2026-01-01", "Housing", "Flat deposit", "1e9", "Bank"]]))
        self.assertEqual(category_totals(clean)["total"].iloc[0], 1e9)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_data("does_not_exist.csv")

    def test_missing_column_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.csv")
            with open(path, "w") as f:
                f.write("date,amount\n2026-01-01,10\n")
            with self.assertRaises(ValueError):
                load_data(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
