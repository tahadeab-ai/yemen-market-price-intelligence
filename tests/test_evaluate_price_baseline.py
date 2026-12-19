import csv
import unittest
from io import StringIO

from scripts.evaluate_price_baseline import backtest, parse_month, read_months


class PriceBaselineTest(unittest.TestCase):
    def test_horizon_two_never_uses_intervening_month(self):
        jan, feb, mar, apr = map(parse_month, ("2023-01", "2023-02", "2023-03", "2023-04"))
        months = {jan: {"A": 10}, feb: {"A": 50}, mar: {"A": 20, "new": 500},
                  apr: {"A": 70, "new": 600}}
        result = backtest(months, first=feb, last=mar, horizon=2)
        first, second = result["folds"]
        self.assertEqual(first["mae_yer"], 10)
        self.assertEqual(second["mae_yer"], 20)
        self.assertEqual(result["pooled"]["coverage"], 0.5)
        self.assertEqual(result["pooled"]["mae_yer"], 15)
        self.assertAlmostEqual(result["pooled"]["rmse_yer"], 250 ** 0.5)

    def test_missing_month_is_not_filled_and_history_can_bridge_it(self):
        jan, feb, mar = map(parse_month, ("2023-01", "2023-02", "2023-03"))
        result = backtest({jan: {"A": 20}, mar: {"A": 35}}, first=feb, last=mar)
        self.assertIsNone(result["folds"][0]["coverage"])
        self.assertEqual(result["folds"][0]["historical_series_without_target"], 1)
        self.assertEqual(result["folds"][1]["mae_yer"], 15)

    def test_yer_and_series_dimensions(self):
        rows = StringIO("""date,admin1,admin2,market,commodity,unit,pricetype,currency,price
#date,A,B,C,Rice,KG,Retail,YER,0
2023-01-01,A,B,C,Rice,KG,Retail,YER,10
2023-01-02,A,B,C,Rice,KG,Retail,YER,30
2023-01-02,A,B,C,Rice,KG,Retail,USD,500
2023-01-02,A,B,C,Rice,KG,Retail,YER,NaN
2023-01-02,A,B,C,Rice,Bag,Retail,YER,300
2023-01-02,A,B,C,Rice,KG,Wholesale,YER,7
2023-01-02,A,D,C,Rice,KG,Retail,YER,99
""")
        months, exclusions = read_months(csv.DictReader(rows))
        self.assertEqual(sorted(months[parse_month("2023-01")].values()), [7, 20, 99, 300])
        self.assertEqual(exclusions, {"hxl": 1, "non_yer": 1, "invalid": 1})

    def test_rejects_target_after_observed_range(self):
        jan = parse_month("2023-01")
        with self.assertRaisesRegex(ValueError, "exceeds"):
            backtest({jan: {"A": 10}}, first=jan, last=jan, horizon=2)


if __name__ == "__main__":
    unittest.main()
