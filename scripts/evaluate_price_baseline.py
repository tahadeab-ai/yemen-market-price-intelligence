"""Monthly last-observed-price benchmark for a local WFP/HDX CSV."""
import argparse
import csv
import json
from collections import defaultdict, deque
from datetime import date
from hashlib import sha256
from io import StringIO
from math import exp, isfinite, log, sqrt
from pathlib import Path
from statistics import median

# Units and price types must never share historical observations.
KEY_FIELDS = ("admin1", "admin2", "market", "commodity", "unit", "pricetype")
REQUIRED = {*KEY_FIELDS, "date", "currency", "price"}
TREND_WINDOW = 24
TREND_MIN_SAMPLES = 8
TREND_CLIP = log(1.5)


def month_index(value):
    return value.year * 12 + value.month - 1


def month_label(index):
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def read_months(reader):
    """Return monthly medians by series and counts for all excluded rows."""
    missing = REQUIRED - set(reader.fieldnames or ())
    if missing:
        raise ValueError("Missing CSV fields: " + ", ".join(sorted(missing)))
    prices = {}
    exclusions = {"hxl": 0, "non_yer": 0, "invalid": 0}
    for row in reader:
        raw_date = (row["date"] or "").strip()
        if raw_date.startswith("#"):
            exclusions["hxl"] += 1
            continue
        if (row["currency"] or "").strip().upper() != "YER":
            exclusions["non_yer"] += 1
            continue
        key = tuple((row[name] or "").strip() for name in KEY_FIELDS)
        try:
            month = month_index(date.fromisoformat(raw_date))
            price = float(row["price"])
        except (TypeError, ValueError):
            exclusions["invalid"] += 1
            continue
        if not all(key) or not isfinite(price) or price <= 0:
            exclusions["invalid"] += 1
            continue
        prices.setdefault(month, {}).setdefault(key, []).append(price)
    return {month: {key: median(values) for key, values in series.items()}
            for month, series in prices.items()}, exclusions


def trend_group(key):
    # Commodity, unit and price type; never pool kilograms and bags.
    return key[3:]


def backtest(months, *, first, last, horizon=1, compare_growth=False):
    """Origin is the first day of a month; horizon 1 predicts that month."""
    if first > last or horizon < 1:
        raise ValueError("Require first origin <= last origin and positive horizon")
    if not months or last + horizon - 1 > max(months):
        raise ValueError("Last target month exceeds the available observations")
    history = {}
    history_month = {}
    training_months = deque()
    growth_absolute_total = growth_squared_total = 0.0
    total_adjusted = 0
    ordered = iter(sorted(months))
    next_month = next(ordered, None)
    folds = []
    total_observed = total_scored = 0
    total_absolute = total_squared = 0.0
    for origin in range(first, last + 1):
        while next_month is not None and next_month < origin:
            earlier = months[next_month]
            if compare_growth:
                exact_lag = months.get(next_month - horizon, {})
                training_months.append((next_month, [
                    (trend_group(key), log(price) - log(exact_lag[key]))
                    for key, price in earlier.items() if key in exact_lag
                ]))
                history_month.update(dict.fromkeys(earlier, next_month))
            history.update(earlier)
            next_month = next(ordered, None)
        target = origin + horizon - 1
        truth = months.get(target, {})
        errors = [price - history[key] for key, price in truth.items()
                  if key in history]
        observed, scored = len(truth), len(errors)
        absolute = sum(map(abs, errors))
        squared = sum(error * error for error in errors)
        total_observed += observed
        total_scored += scored
        total_absolute += absolute
        total_squared += squared
        comparison = {}
        if compare_growth:
            while training_months and training_months[0][0] < origin - TREND_WINDOW:
                training_months.popleft()
            grouped = defaultdict(list)
            for _, training in training_months:
                for group, change in training:
                    grouped[group].append(change)
            growth = {group: exp(max(-TREND_CLIP, min(TREND_CLIP, median(changes))))
                      for group, changes in grouped.items() if len(changes) >= TREND_MIN_SAMPLES}
            adjusted = 0
            model_errors = []
            for key, price in truth.items():
                if key not in history:
                    continue
                multiplier = growth.get(trend_group(key)) if history_month[key] == origin - 1 else None
                adjusted += multiplier is not None
                model_errors.append(price - history[key] * (1 if multiplier is None else multiplier))
            model_absolute = sum(map(abs, model_errors))
            model_squared = sum(error * error for error in model_errors)
            growth_absolute_total += model_absolute
            growth_squared_total += model_squared
            total_adjusted += adjusted
            comparison["pooled_growth"] = {
                **metrics(observed, scored, model_absolute, model_squared),
                "adjusted_rows": adjusted,
                "persistence_fallback_rows": scored - adjusted,
            }
        folds.append({
            "origin_month": month_label(origin), "target_month": month_label(target),
            "historical_series_without_target": sum(key not in truth for key in history),
            **metrics(observed, scored, absolute, squared),
            **comparison,
        })
    report = {"horizon_months": horizon, "folds": folds,
              "pooled": metrics(total_observed, total_scored, total_absolute, total_squared)}
    if compare_growth:
        report["growth_configuration"] = {
            "group_fields": KEY_FIELDS[3:], "window_months": TREND_WINDOW,
            "minimum_training_pairs": TREND_MIN_SAMPLES, "max_multiplier": exp(TREND_CLIP),
        }
        report["pooled_growth"] = {
            **metrics(total_observed, total_scored, growth_absolute_total, growth_squared_total),
            "adjusted_rows": total_adjusted,
            "persistence_fallback_rows": total_scored - total_adjusted,
        }
    return report


def metrics(observed, scored, absolute, squared):
    return {"observed": observed, "scored": scored, "cold_start": observed - scored,
            "coverage": scored / observed if observed else None,
            "mae_yer": absolute / scored if scored else None,
            "rmse_yer": sqrt(squared / scored) if scored else None}


def parse_month(value):
    try:
        return month_index(date.fromisoformat(value + "-01"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected YYYY-MM") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--first-origin", required=True, type=parse_month)
    parser.add_argument("--last-origin", required=True, type=parse_month)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--compare-growth", action="store_true")
    args = parser.parse_args()
    try:
        raw = args.csv.read_bytes()
        months, exclusions = read_months(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))
        result = backtest(months, first=args.first_origin, last=args.last_origin,
                          horizon=args.horizon, compare_growth=args.compare_growth)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    result.update(source_sha256=sha256(raw).hexdigest(), excluded_rows=exclusions,
                  key_fields=KEY_FIELDS, method="monthly_median_last_observed_yer")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
