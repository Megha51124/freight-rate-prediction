"""Train LightGBM on log rate per mile and compare it with the route baseline (train Jan-Aug, test Sep-Oct)."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from data import clean, fit_cleaning_stats, flag_rate_outliers, load_all
from features import FEATURES, apply_history, build_features, fit_history, oof_history, rate_per_mile
from validate import mae, mape, route_baseline, time_split

PARAMS = dict(
    objective="huber", alpha=0.1,  # squared loss below ~10% error, linear above
    n_estimators=1000, learning_rate=0.03, num_leaves=31, min_child_samples=50,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    random_state=0, verbose=-1,
)


def fit_model(X, y):
    """Fit LightGBM on log rate per mile."""
    return lgb.LGBMRegressor(**PARAMS).fit(X, y)


def predict_dollars(model, X):
    """Convert the log rate-per-mile prediction back to a dollar rate."""
    return np.exp(model.predict(X)) * X["distance"]


def prepare(train_raw, others, market_rows):
    """Clean all frames, drop training outliers, and build feature tables."""
    stats = fit_cleaning_stats(train_raw, market_rows)
    train = clean(train_raw, stats)
    train = train[~flag_rate_outliers(train)]
    history = fit_history(train)
    X_train = build_features(train, oof_history(train))
    cleaned = [clean(df, stats) for df in others]
    X_others = [build_features(df, apply_history(df, history)) for df in cleaned]
    return train, X_train, cleaned, X_others


VARIANTS = {
    "LightGBM all features": FEATURES,
    "LightGBM without quote_signal": [f for f in FEATURES if f != "quote_signal"],
    "LightGBM without market_index": [f for f in FEATURES if f != "market_index"],
}

# Walk-forward folds: train on everything before test_start, test until test_end (exclusive)
FOLDS = [
    ("train Jan-Jun, test Jul-Aug", "2025-07-01", "2025-09-01"),
    ("train Jan-Jul, test Aug-Sep", "2025-08-01", "2025-10-01"),
    ("train Jan-Aug, test Sep-Oct", "2025-09-01", "2025-11-01"),
]


def score(y, pred, keep):
    """MAE and MAPE on all test rows and on rows that are not outliers."""
    return {
        "MAE $ (all)": mae(y, pred), "MAPE % (all)": mape(y, pred),
        "MAE $ (no outliers)": mae(y[keep], pred[keep]), "MAPE % (no outliers)": mape(y[keep], pred[keep]),
    }


def evaluate(train_raw, test_raw, market_rows, variants, extra=()):
    """Fit the baseline and each LightGBM variant on one split; return scores, models and extra features."""
    train, X_train, (test, *_), (X_test, *X_extra) = prepare(train_raw, [test_raw, *extra], market_rows)
    y_train = np.log(rate_per_mile(train))
    keep = ~flag_rate_outliers(test, reference=train)

    predictions = {"Route baseline": route_baseline(train, test)[0]}
    models = {}
    for name, cols in variants.items():
        models[name] = fit_model(X_train[cols], y_train)
        predictions[name] = predict_dollars(models[name], X_test[cols])

    rows = [{"model": name, **score(test["posted_rate"], pred, keep)} for name, pred in predictions.items()]
    info = {"train_loads": len(train), "test_loads": len(test), "test_outliers": int((~keep).sum())}
    return pd.DataFrame(rows).set_index("model"), models, X_extra, info


def walk_forward(train_test, market_rows):
    """Score the baseline, all features and no market_index on each walk-forward fold, plus the average."""
    variants = {k: VARIANTS[k] for k in ["LightGBM all features", "LightGBM without market_index"]}
    dates = train_test["date"]
    tables = {}
    for label, test_start, test_end in FOLDS:
        train_raw = train_test[dates < test_start]
        test_raw = train_test[(dates >= test_start) & (dates < test_end)]
        tables[label], _, _, info = evaluate(train_raw, test_raw, market_rows, variants)
        print(f"  {label}: train {info['train_loads']:,} | test {info['test_loads']:,} "
              f"({info['test_outliers']} outliers)")
    tables["average of 3 folds"] = sum(tables.values()) / len(tables)
    return pd.concat(tables, names=["fold", "model"])


def main():
    train_test, validation, december = load_all()
    market_rows = pd.concat([train_test, validation])
    train_raw, test_raw = time_split(train_test)
    table, models, (X_dec,), info = evaluate(train_raw, test_raw, market_rows, VARIANTS, extra=[december])
    print(f"Train Jan-Aug: {info['train_loads']:,} loads | Test Sep-Oct: {info['test_loads']:,} loads "
          f"({info['test_outliers']} outliers)\n")
    print(table.round(2).to_string())

    model = models["LightGBM all features"]
    gain = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
    print("\nTop feature importances (share of total gain, %):")
    print((100 * gain / gain.sum()).sort_values(ascending=False).head(10).round(1).to_string())

    dec_pred = predict_dollars(model, X_dec)
    print(f"\nDecember Lexington -> Fort Wayne (Dry Van, 360 mi, 32,000 lb), 31 days: "
          f"min ${dec_pred.min():,.0f}  max ${dec_pred.max():,.0f}  mean ${dec_pred.mean():,.0f}  "
          f"(training range for this lane: $758-$934)")

    print("\nWalk-forward check:")
    print(walk_forward(train_test, market_rows).round(2).to_string())


if __name__ == "__main__":
    main()
