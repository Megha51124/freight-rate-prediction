"""Loading and cleaning for train, validation and December data."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_csv(name):
    """Read a CSV from data/ with the date column parsed."""
    return pd.read_csv(DATA_DIR / name, parse_dates=["date"])


def load_all():
    """Return (train_test, validation, december) as raw DataFrames."""
    return (
        load_csv("train_test.csv"),
        load_csv("validation.csv"),
        load_csv("december_chart_inputs.csv"),
    )


def fit_cleaning_stats(train, market_rows):
    """Learn the values used to fill gaps.

    train: training rows only (weight medians, city coordinates, quote_signal median).
    market_rows: train + validation rows (daily market_index averages; an input, not the target).
    """
    weight_median = train["weight"].abs().groupby(train["equipment"]).median()

    pickups = train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1)
    deliveries = train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1)
    city_coords = pd.concat([pickups, deliveries]).groupby("city")[["lat", "lon"]].first()

    return {
        "weight_median": weight_median,
        "city_coords": city_coords,
        "daily_market_index": market_rows.groupby("date")["market_index"].mean(),
        "market_index_median": market_rows["market_index"].median(),
        "quote_signal_median": train["quote_signal"].median(),
    }


def clean(df, stats):
    """Apply the same cleaning to any frame. Never drops rows."""
    out = df.copy()

    # Weight: negatives are sign errors; missing -> equipment median from training
    out["weight_was_missing"] = out["weight"].isna().astype(int)
    out["weight"] = out["weight"].abs()
    out["weight"] = out["weight"].fillna(out["equipment"].map(stats["weight_median"]))

    # market_index: missing (or absent, for December) -> that date's average.
    # Kept for the comparisons in train.py; the final model does not use it.
    if "market_index" not in out:
        out["market_index"] = np.nan
    daily = out["date"].map(stats["daily_market_index"])
    out["market_index"] = out["market_index"].fillna(daily).fillna(stats["market_index_median"])

    # quote_signal: absent for December -> training median
    if "quote_signal" not in out:
        out["quote_signal"] = np.nan
    out["quote_signal"] = out["quote_signal"].fillna(stats["quote_signal_median"])

    # Coordinates: absent for December -> look up per city (NaN if the city is unknown)
    coords = stats["city_coords"]
    for side in ["pickup", "delivery"]:
        for axis in ["lat", "lon"]:
            col = f"{side}_{axis}"
            if col not in out:
                out[col] = np.nan
            out[col] = out[col].fillna(out[side].map(coords[axis]))

    assert len(out) == len(df), "cleaning must never drop rows"
    return out


def flag_rate_outliers(df, reference=None, low=0.5, high=2.2, min_route_loads=3):
    """Flag loads whose rate per mile is far from their route's normal price.

    Normal price = median rate per mile of the same pickup -> delivery route in `reference`
    (defaults to df itself). Routes with fewer than `min_route_loads` reference loads fall back
    to a simple $1-$5 per mile rule. Use only to drop rows from training or to report metrics.
    """
    reference = df if reference is None else reference
    ref_route = reference["pickup"] + " -> " + reference["delivery"]
    route_stats = (reference["posted_rate"] / reference["distance"]).groupby(ref_route).agg(["median", "size"])

    route = df["pickup"] + " -> " + df["delivery"]
    rpm = df["posted_rate"] / df["distance"]
    route_median = route.map(route_stats["median"])
    enough_history = route.map(route_stats["size"]).fillna(0) >= min_route_loads

    ratio = rpm / route_median
    by_route = (ratio < low) | (ratio > high)
    by_simple_rule = (rpm < 1) | (rpm > 5)
    return pd.Series(np.where(enough_history, by_route, by_simple_rule), index=df.index)
