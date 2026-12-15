# Rolling-origin benchmark

Run from the repository root against a local copy of the WFP/HDX CSV (see
[data source](../data/raw/README.md)). Pin the snapshot by retaining the report's
input SHA-256. Do not commit the raw CSV or per-market records.

```sh
python scripts/evaluate_price_baseline.py /path/to/wfp_food_prices_yem.csv \
  --first-origin 2023-01 --last-origin 2023-12 --horizon 1 --compare-growth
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
  This comparison does not reuse those clusters, scores, or artifacts.

## Trainable comparison

With `--compare-growth`, each fold estimates an interpretable growth factor
from its previous 24 calendar months of observed labels. It uses the median
log ratio of two monthly medians exactly one forecast horizon apart, grouped
by commodity, unit, and price type. The future target is never a training
label and no global fit is used. A group needs eight training pairs; its
multiplier is bounded to [1/1.5, 1.5]. A stale preceding observation or an
unsupported group falls back to the same last-observed price. The report
separates adjusted and fallback cases and scores both methods on identical
observed series-months. This simple candidate is not a substitute for
re-estimating the notebook's Ridge, Random Forest and LightGBM scores.

The synthetic checks verify time boundaries and aggregation. The public-data run below is separate.

## WFP snapshot result (2026-12-15 UTC)

Source: World Food Programme, [Yemen – Food Prices on HDX](https://data.humdata.org/dataset/wfp-food-prices-for-yemen), [resource 2f0c1d18-d42d-4e43-b928-1bd1fc7f6c90](https://data.humdata.org/dataset/98574e10-6866-4f13-a2b1-3c8312801af5/resource/2f0c1d18-d42d-4e43-b928-1bd1fc7f6c90/download/wfp_food_prices_yem.csv). HDX lists [CC BY 3.0 IGO](https://creativecommons.org/licenses/by/3.0/igo/legalcode). The CSV was not copied into this repository.

Format: 24 monthly targets, January 2023 through December 2024 at both
horizons. The three-month evaluation shifts origins back by two months
to keep the targets comparable. Scores weight each observed eligible
series-month equally; accuracy is conditional on prior-history coverage.

| Horizon | Scored / observed | Baseline MAE | Growth MAE | Baseline RMSE | Growth RMSE | Growth-adjusted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 month | 10299 / 10309 | 804.68 | 804.84 | 4259.32 | 4259.33 | 10260 |
| 3 months | 10299 / 10309 | 1454.88 | 1467.28 | 7067.33 | 7074.14 | 10194 |

Errors are in YER. The growth estimator did not improve MAE or RMSE at
either horizon in this snapshot; keep persistence as the reference.
This is not evidence that no other model can improve it. No significance
test was run. The 10 unscored targets at each horizon lack earlier prices
for their own series; the result does not establish cold-start accuracy.

Reproduce with Python 3.12.16 and evaluator revision [`76a47727`](https://github.com/tahadeab-ai/yemen-market-price-intelligence/commit/76a477276914b07ca2024ea9442a4bf3b28c5f2a). Input SHA-256:
`72fcc7b24e3427716bf731d9dd768ba8fe62e55f10c9486b6812924c840bcd4e`.
The source URL is live; if the digest has changed, this is a new snapshot.
Both runs were repeated with byte-identical aggregate JSON reports.

```sh
python scripts/evaluate_price_baseline.py /path/to/wfp_food_prices_yem.csv \
  --first-origin 2023-01 --last-origin 2024-12 --horizon 1 --compare-growth
python scripts/evaluate_price_baseline.py /path/to/wfp_food_prices_yem.csv \
  --first-origin 2022-11 --last-origin 2024-10 --horizon 3 --compare-growth
```
