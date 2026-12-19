"""Time-based validation of the baselines: train Jan-Aug, test Sep-Oct."""
import numpy as np
import pandas as pd

from data import clean, fit_cleaning_stats, flag_rate_outliers, load_all

TEST_START = pd.Timestamp("2025-09-01")


def time_split(df):
    """Split by pickup date: before Sep 1 -> train, Sep 1 onwards -> test."""
    return df[df["date"] < TEST_START].copy(), df[df["date"] >= TEST_START].copy()


def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def mape(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred) / y_true) * 100


def equipment_baseline(train, test):
    """Median rate per mile by equipment x distance."""
    rpm = (train["posted_rate"] / train["distance"]).groupby(train["equipment"]).median()
    return test["equipment"].map(rpm) * test["distance"]


def route_baseline(train, test):
    """Median rate per mile by route and equipment x distance; unseen combos use the equipment median."""
    rpm = train["posted_rate"] / train["distance"]
    by_route = rpm.groupby([train["pickup"], train["delivery"], train["equipment"]]).median()
    by_equipment = rpm.groupby(train["equipment"]).median()

    keys = pd.MultiIndex.from_frame(test[["pickup", "delivery", "equipment"]])
    test_rpm = pd.Series(by_route.reindex(keys).to_numpy(), index=test.index)
    used_fallback = test_rpm.isna()
    test_rpm = test_rpm.fillna(test["equipment"].map(by_equipment))
    return test_rpm * test["distance"], used_fallback


def main():
    train_test, validation, _ = load_all()
    train, test = time_split(train_test)

    stats = fit_cleaning_stats(train, market_rows=pd.concat([train_test, validation]))
    train, test = clean(train, stats), clean(test, stats)

    train_outlier = flag_rate_outliers(train)
    train = train[~train_outlier]
    test_outlier = flag_rate_outliers(test, reference=train)

    print(f"Train Jan-Aug: {len(train):,} loads after dropping {train_outlier.sum()} outliers")
    print(f"Test  Sep-Oct: {len(test):,} loads, of which {test_outlier.sum()} flagged as outliers")

    route_pred, used_fallback = route_baseline(train, test)
    print(f"Route baseline used the equipment fallback for {used_fallback.sum():,} test loads "
          f"({used_fallback.mean():.1%})\n")

    predictions = {
        "Equipment baseline": equipment_baseline(train, test),
        "Route baseline": route_pred,
    }
    y = test["posted_rate"]
    keep = ~test_outlier
    rows = []
    for name, pred in predictions.items():
        rows.append({
            "baseline": name,
            "MAE $ (all)": mae(y, pred),
            "MAPE % (all)": mape(y, pred),
            "MAE $ (no outliers)": mae(y[keep], pred[keep]),
            "MAPE % (no outliers)": mape(y[keep], pred[keep]),
        })
    print(pd.DataFrame(rows).set_index("baseline").round(2).to_string())


if __name__ == "__main__":
    main()
