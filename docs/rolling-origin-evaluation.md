# Rolling-origin benchmark

Run from the repository root against a local copy of the WFP/HDX CSV (see
[data source](../data/raw/README.md)). Pin the snapshot by retaining the report's
input SHA-256. Do not commit the raw CSV or per-market records.

```sh
python scripts/evaluate_price_baseline.py /path/to/wfp_food_prices_yem.csv \
  --first-origin 2023-01 --last-origin 2023-12 --horizon 1
```

- Each forecast origin is the start of a calendar month. Horizon 1 predicts
  that month's median; horizon 2 predicts the following month's median.
  Targets are constrained to the range of observed months. Pick complete
  months in your snapshot; the script cannot infer whether its final month
  is complete.
- Each series is governorate, district, market, commodity, unit and price
  type. Only explicitly YER-denominated, finite positive quotes are used.
  Multiple valid observations in the same series and month are reduced to
  their median.
- The naive prediction is its latest observed monthly median strictly before
  the origin. Missing target values are never imputed. Cold-start series
  (observed target but no earlier price) have no baseline prediction.
  Report observed/scored coverage and missing historical targets separately.
- Pooled MAE and RMSE in YER weight each scored series-month equally.
  Compare a trained model on the **same** origins, horizons and scored
  series-months, then report any additional model coverage separately.
- This is an observation-date backtest, not a historical publication-vintage
  reconstruction. If older quotes were published late or revised, a current
  snapshot cannot establish their real-time availability.
- The current notebook's historical model scores are not a clean comparison:
  it builds market clusters from all dates and passes those labels to the
  forecasting models. Refit that feature from pre-origin data or remove it,
  and refit every supervised preprocessing step separately by origin.
  No model ranking or real-data baseline result is supplied by this change.
