"""Run the price CSV checks from the repository root using Python 3.12.

    python -m pip install -r tests/requirements-notebook-validation.txt
    python -B -m unittest discover -s tests -p test_notebook_validation.py -v
"""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/yemen_market_forecasting.ipynb"
MARKER = "# validation-entry-point: price-csv"
HEADER = (
    "date,price,usdprice,latitude,longitude,admin1,admin2,market,"
    "category,commodity,unit,pricetype\n"
)


def row(date, price, usd="2", lat="4", lon="5"):
    return (
        f"{date},{price},{usd},{lat},{lon},Synthetic Region,Synthetic District,"
        "Synthetic Market,Synthetic Category,Synthetic Commodity,kg,Retail\n"
    )


class NotebookValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        matches = [source for source in sources if MARKER in source.splitlines()]
        if len(matches) != 1:
            raise AssertionError(f"Expected one {MARKER!r} cell, found {len(matches)}")
        cls.cell = compile(matches[0], f"{NOTEBOOK} (price CSV validation)", "exec")

    def run_cell(self, csv):
        namespace = {"pd": pd, "np": np, "LOCAL_RAW_PATH": io.StringIO(csv)}
        output = io.StringIO()
        with redirect_stdout(output):
            exec(self.cell, namespace)  # noqa: S102
        return namespace["df"], output.getvalue()

    def test_mixed_input_keeps_only_valid_observations_in_date_order(self):
        rejected_prices = ("inf", "-inf", "0", "-1", "invalid", "")
        csv = HEADER + "".join([
            row("#date", "#value"),
            row("2024-01-01", "6", "inf", "-inf", "invalid"),
            row("bad-date", "5"),
            row("2023-01-01", "5"),
            *(row("2023-03-01", price) for price in rejected_prices),
        ])
        cleaned, audit = self.run_cell(csv)
        self.assertEqual(cleaned["price"].tolist(), [5, 6])
        self.assertTrue(cleaned["date"].is_monotonic_increasing)
        self.assertTrue(cleaned.loc[1, ["usdprice", "latitude", "longitude"]].isna().all())
        self.assertIn("1 HXL tags, 1 invalid dates, 6 invalid", audit)

    def test_empty_file_reports_missing_header(self):
        with self.assertRaisesRegex(ValueError, "empty or has no header"):
            self.run_cell("")

    def test_missing_columns_are_reported_together(self):
        missing = (
            "admin1, admin2, category, commodity, latitude, longitude, "
            "market, pricetype, unit, usdprice"
        )
        with self.assertRaisesRegex(ValueError, f"missing required columns: {missing}"):
            self.run_cell("date,price\n2023-01-01,5\n")

    def test_header_only_reports_no_observations(self):
        with self.assertRaisesRegex(ValueError, "no observations"):
            self.run_cell(HEADER)

    def test_all_invalid_rows_report_no_observations(self):
        csv = HEADER + row("#date", "#value") + row("2023-01-01", "inf") + row("bad-date", "5")
        with self.assertRaisesRegex(ValueError, "no observations"):
            self.run_cell(csv)

class ForecastFeatureTests(unittest.TestCase):
    def test_split_does_not_require_or_consume_full_history_clusters(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        marker = "# validation-entry-point: forecast-features"
        sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        matches = [source for source in sources if marker in source.splitlines()]
        self.assertEqual(len(matches), 1)
        code = compile(matches[0], f"{NOTEBOOK} (forecast features)", "exec")
        df = pd.DataFrame({
            "date": pd.to_datetime(["2022-12-01", "2023-01-01"]),
            "price": [10, 20],
            "log_price": np.log1p([10, 20]),
            "year": [2022, 2023],
            "month": [12, 1],
            "quarter": [4, 1],
            "day": [1, 1],
            "dayofweek": [3, 6],
            "month_sin": [0, 0.5],
            "month_cos": [1, 0.866],
            "trend_step": [12, 13],
            "latitude": [14, 14],
            "longitude": [44, 44],
            **{name: ["synthetic", "synthetic"] for name in (
                "admin1", "admin2", "market", "category", "commodity", "unit", "pricetype"
            )},
        })

        def execute(frame):
            namespace = {"df": frame}
            with redirect_stdout(io.StringIO()):
                exec(code, namespace)  # noqa: S102
            return namespace["X_train"], namespace["X_test"]

        train, evaluation = execute(df)
        self.assertEqual(train.index.tolist(), [0])
        self.assertEqual(evaluation.index.tolist(), [1])
        changed_train, changed_eval = execute(df.assign(market_cluster=[99, 101]))
        pd.testing.assert_frame_equal(train, changed_train)
        pd.testing.assert_frame_equal(evaluation, changed_eval)
