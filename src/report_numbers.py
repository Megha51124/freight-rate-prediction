"""Print the supporting figures quoted in the report. Read-only: writes no files."""
import calendar

import numpy as np
import pandas as pd

from data import DATA_DIR, clean, fit_cleaning_stats, flag_rate_outliers, load_all
from features import FEATURES, rate_per_mile
from predict import FINAL_FEATURES
from train import FOLDS, VARIANTS, fit_model, predict_dollars, prepare
from validate import mape, time_split

pd.set_option("display.width", 160)


def header(title):
    print(f"\n=== {title}")


def per_month_bias(train_test, market_rows):
    """Median bias and clean MAPE per test month, for each walk-forward fold."""
    dates = train_test["date"]
    rows = []
    for label, start, end in FOLDS:
        train, X_train, (test,), (X_test,) = prepare(
            train_test[dates < start], [train_test[(dates >= start) & (dates < end)]], market_rows)
        y_train = np.log(rate_per_mile(train))
        keep = ~flag_rate_outliers(test, reference=train)
        month = test["date"].dt.month
        for name in ["LightGBM all features", "LightGBM without market_index"]:
            cols = VARIANTS[name]
            pred = predict_dollars(fit_model(X_train[cols], y_train), X_test[cols])
            error = ((pred / test["posted_rate"] - 1) * 100)[keep]
            for m, e in error.groupby(month[keep]):
                rows.append({"fold": label, "month": calendar.month_abbr[m], "model": name.replace("LightGBM ", ""),
                             "median bias %": e.median(), "MAPE %": e.abs().mean()})
    df = pd.DataFrame(rows)
    order = pd.MultiIndex.from_frame(df[["fold", "month"]].drop_duplicates())  # keep time order
    table = df.pivot_table(index=["fold", "month"], columns="model", values=["median bias %", "MAPE %"])
    return table.reindex(order).reindex(columns=["median bias %", "MAPE %"], level=0)


def feature_tests(train_test, market_rows):
    """Sep-Oct test with quote_signal / market_index removed, and with only the weekly part of market_index."""
    train_raw, test_raw = time_split(train_test)
    train, X_train, (test,), (X_test,) = prepare(train_raw, [test_raw], market_rows)
    # Weekly part = daily average market_index minus its centred 28-day average
    daily = market_rows.groupby("date")["market_index"].mean()
    trend = daily.rolling(28, center=True, min_periods=7).mean()
    for X, df in [(X_train, train), (X_test, test)]:
        X["market_index_weekly"] = df["market_index"] - df["date"].map(trend)

    no_mi = [f for f in FEATURES if f != "market_index"]
    variants = {
        "all features": FEATURES,
        "without quote_signal": [f for f in FEATURES if f != "quote_signal"],
        "without market_index": no_mi,
        "without market_index and quote_signal": [f for f in no_mi if f != "quote_signal"],
        "weekly part instead of market_index": no_mi + ["market_index_weekly"],
    }
    y_train = np.log(rate_per_mile(train))
    keep = ~flag_rate_outliers(test, reference=train)
    y, month = test["posted_rate"], test["date"].dt.month
    rows = []
    for name, cols in variants.items():
        pred = predict_dollars(fit_model(X_train[cols], y_train), X_test[cols])
        bias = ((pred / y - 1) * 100)[keep].groupby(month[keep]).median()
        rows.append({"variant": name, "MAPE % (all)": mape(y, pred), "MAPE % (no outliers)": mape(y[keep], pred[keep]),
                     "median bias % Sep": bias[9], "median bias % Oct": bias[10]})
    return pd.DataFrame(rows).set_index("variant")


def market_vs_price(train_test, market_rows):
    """Per month: mean market_index, average price vs each route+equipment's normal level, and price spread."""
    data = clean(train_test, fit_cleaning_stats(train_test, market_rows))
    data = data[~flag_rate_outliers(data)]
    rpm = rate_per_mile(data)
    log_vs_normal = np.log(rpm / rpm.groupby([data["pickup"], data["delivery"], data["equipment"]]).transform("median"))
    by_month = pd.DataFrame({"mi": data["market_index"], "lvn": log_vs_normal}).groupby(data["date"].dt.month)
    table = pd.DataFrame({
        "mean market_index": by_month["mi"].mean(),
        "price vs normal %": 100 * (np.exp(by_month["lvn"].mean()) - 1),
        "price spread (std of log)": by_month["lvn"].std(),
    })
    table.index = [calendar.month_abbr[m] for m in table.index]
    return table


def final_model_figures(train_test, validation, market_rows):
    """Importances, validation prediction summary and unseen-route shares for the final model."""
    train, X_train, (val,), (X_val,) = prepare(train_test, [validation], market_rows)
    model = fit_model(X_train[FINAL_FEATURES], np.log(rate_per_mile(train)))
    print(f"Final model trained on {len(train):,} Jan-Oct loads")

    gain = pd.Series(model.booster_.feature_importance("gain"), index=FINAL_FEATURES)
    print("\nFeature importances (share of total gain, %):")
    print((100 * gain / gain.sum()).sort_values(ascending=False).round(1).to_string())

    pred = predict_dollars(model, X_val[FINAL_FEATURES]).round(2)
    per_mile = pred / val["distance"]
    print(f"\nValidation predictions: min ${pred.min():,.2f}  max ${pred.max():,.2f}  "
          f"mean ${pred.mean():,.2f}  median ${pred.median():,.2f}")
    print(f"Predicted $/mile: min {per_mile.min():.3f}  max {per_mile.max():.3f}  median {per_mile.median():.3f}")
    print("Mean prediction by equipment:", pred.groupby(val["equipment"]).mean().round(2).to_dict())

    saved = pd.read_csv(DATA_DIR.parent / "validation_predictions.csv").set_index("load_id")["predicted_rate"]
    print("Matches validation_predictions.csv:", bool(np.allclose(saved.loc[val["load_id"]].to_numpy(), pred.to_numpy())))

    train_unseen, val_unseen = (X_train["route_loads"] == 0), (X_val["route_loads"] == 0)
    print(f"\nRows on a route with no training history: training (out-of-fold) {train_unseen.sum():,} "
          f"({train_unseen.mean():.2%}) | validation {val_unseen.sum():,} ({val_unseen.mean():.2%})")


def main():
    train_test, validation, _ = load_all()
    market_rows = pd.concat([train_test, validation])

    header("Per-month median bias and clean MAPE, walk-forward folds (outliers excluded)")
    print(per_month_bias(train_test, market_rows).round(2).to_string())

    header("Feature tests on the Sep-Oct split (train Jan-Aug)")
    print(feature_tests(train_test, market_rows).round(2).to_string())

    header("Market level vs price by month (Jan-Oct, outliers removed)")
    print(market_vs_price(train_test, market_rows).round(4).to_string())

    header("Final model (all Jan-Oct, without market_index)")
    final_model_figures(train_test, validation, market_rows)


if __name__ == "__main__":
    main()
