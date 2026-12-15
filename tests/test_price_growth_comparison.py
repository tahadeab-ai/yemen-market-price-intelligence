import unittest

from scripts.evaluate_price_baseline import backtest, parse_month


def series(identifier, unit="KG"):
    return ("A", "B", identifier, "Rice", unit, "Retail")


class GrowthComparisonTest(unittest.TestCase):
    def test_horizon_two_fits_only_prior_labels_and_computes_paired_error(self):
        jan = parse_month("2023-01")
        origin = jan + 4
        keys = [series(str(i)) for i in range(8)]
        stale = series("stale", "Bag")
        months = {
            jan: dict.fromkeys(keys, 100),
            jan + 1: {**dict.fromkeys(keys, 200), stale: 80},
            jan + 2: dict.fromkeys(keys, 120),
            jan + 3: dict.fromkeys(keys, 240),
            jan + 4: dict.fromkeys(keys, 9999),
            jan + 5: {**dict.fromkeys(keys, 288), stale: 80, series("new"): 5},
        }
        result = backtest(months, first=origin, last=origin, horizon=2, compare_growth=True)
        baseline, growth = result["pooled"], result["pooled_growth"]
        self.assertEqual((baseline["observed"], baseline["scored"]), (10, 9))
        self.assertEqual(growth["coverage"], baseline["coverage"])
        self.assertEqual(growth["adjusted_rows"], 8)
        self.assertEqual(growth["persistence_fallback_rows"], 1)
        self.assertAlmostEqual(growth["mae_yer"], 0, places=10)
        self.assertGreater(baseline["mae_yer"], 40)
        months[jan + 4] = dict.fromkeys(keys, 1)
        amended = backtest(months, first=origin, last=origin, horizon=2, compare_growth=True)
        self.assertEqual(amended, result)

    def test_sparse_or_stale_series_use_same_persistence_and_empty_fold_is_null(self):
        jan = parse_month("2023-01")
        key = series("only")
        months = {jan: {key: 1}, jan + 1: {key: 2}, jan + 3: {key: 3}}
        result = backtest(months, first=jan + 2, last=jan + 3, compare_growth=True)
        self.assertEqual(result["pooled"]["mae_yer"], result["pooled_growth"]["mae_yer"])
        self.assertEqual(result["pooled_growth"]["adjusted_rows"], 0)
        self.assertIsNone(result["folds"][0]["pooled_growth"]["mae_yer"])

    def test_growth_is_not_shared_across_units(self):
        jan = parse_month("2023-01")
        kg = [series(str(i)) for i in range(8)]
        bag = series("0", "Bag")
        months = {
            jan: {**dict.fromkeys(kg, 100), bag: 10},
            jan + 1: {**dict.fromkeys(kg, 120), bag: 10},
            jan + 2: {**dict.fromkeys(kg, 144), bag: 10},
        }
        result = backtest(months, first=jan + 2, last=jan + 2, compare_growth=True)
        self.assertEqual(result["pooled_growth"]["adjusted_rows"], 8)
        self.assertAlmostEqual(result["pooled_growth"]["mae_yer"], 0, places=10)


if __name__ == "__main__":
    unittest.main()
