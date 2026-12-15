"""Monthly last-observed-price benchmark for a local WFP/HDX CSV."""
import argparse
import csv
from datetime import date
from hashlib import sha256
from io import StringIO
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import median

# Units and price types must never share historical observations.
KEY_FIELDS = ("admin1", "admin2", "market", "commodity", "unit", "pricetype")
REQUIRED = {*KEY_FIELDS, "date", "currency", "price"}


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
    exclusions = dict(hxl=0, non_yer=0, invalid=0)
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


def backtest(months, *, first, last, horizon=1):
    """Origin is the first day of a month; horizon 1 predicts that month."""
    if first > last or horizon < 1:
        raise ValueError("Require first origin <= last origin and positive horizon")
    if not months or last + horizon - 1 > max(months):
        raise ValueError("Last target month exceeds the available observations")
    history = {}
    ordered = iter(sorted(months))
    next_month = next(ordered, None)
    folds = []
    total_observed = total_scored = 0
    total_absolute = total_squared = 0.0
    for origin in range(first, last + 1):
        while next_month is not None and next_month < origin:
            history.update(months[next_month])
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
        folds.append({
            "origin_month": month_label(origin), "target_month": month_label(target),
            "historical_series_without_target": sum(key not in truth for key in history),
            **metrics(observed, scored, absolute, squared),
        })
    return {"horizon_months": horizon, "folds": folds,
            "pooled": metrics(total_observed, total_scored, total_absolute, total_squared)}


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
    args = parser.parse_args()
    try:
        raw = args.csv.read_bytes()
        months, exclusions = read_months(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))
        result = backtest(months, first=args.first_origin, last=args.last_origin,
                          horizon=args.horizon)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    result.update(source_sha256=sha256(raw).hexdigest(), excluded_rows=exclusions,
                  key_fields=KEY_FIELDS, method="monthly_median_last_observed_yer")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
