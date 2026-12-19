"""Retrain the final model on all of Jan-Oct and write both prediction files."""
from pathlib import Path

import numpy as np
import pandas as pd

from data import DATA_DIR, load_all
from features import fit_history, rate_per_mile
from train import VARIANTS, fit_model, predict_dollars, prepare

ROOT = Path(__file__).resolve().parents[1]
FINAL_FEATURES = VARIANTS["LightGBM without market_index"]
DECEMBER_FILE = DATA_DIR / "december_chart_inputs.csv"
DECEMBER_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]


def check_validation(pred, validation):
    """12,000 rows, IDs match validation exactly, no duplicates, all predictions positive."""
    assert list(pred.columns) == ["load_id", "predicted_rate"]
    assert len(pred) == 12_000 == len(validation)
    assert pred["load_id"].notna().all() and not pred["load_id"].duplicated().any()
    assert set(pred["load_id"]) == set(validation["load_id"])
    assert np.isfinite(pred["predicted_rate"]).all() and (pred["predicted_rate"] > 0).all()


def check_december(dec):
    """31 rows, original columns in order, all predictions positive."""
    assert list(dec.columns) == DECEMBER_COLUMNS and len(dec) == 31
    assert np.isfinite(dec["predicted_rate"]).all() and (dec["predicted_rate"] > 0).all()


def fallback_counts(df, train):
    """How many rows have a route, pickup city or delivery city never seen in training."""
    history = fit_history(train)
    route_seen = pd.MultiIndex.from_frame(df[["pickup", "delivery"]]).isin(history["route"].index)
    pickup_seen = df["pickup"].isin(history["pickup"].index)
    delivery_seen = df["delivery"].isin(history["delivery"].index)
    return {
        "unseen route": int((~route_seen).sum()),
        "unseen pickup city": int((~pickup_seen).sum()),
        "unseen delivery city": int((~delivery_seen).sum()),
        "any fallback": int((~(route_seen & pickup_seen & delivery_seen)).sum()),
    }


def main():
    train_test, validation, december = load_all()
    train, X_train, (val, dec), (X_val, X_dec) = prepare(
        train_test, [validation, december], market_rows=pd.concat([train_test, validation]))
    model = fit_model(X_train[FINAL_FEATURES], np.log(rate_per_mile(train)))
    print(f"Trained on {len(train):,} Jan-Oct loads (outliers removed)")

    val_pred = pd.Series(predict_dollars(model, X_val[FINAL_FEATURES]).round(2).to_numpy(), index=val["load_id"])
    template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    template["predicted_rate"] = template["load_id"].map(val_pred)
    check_validation(template, validation)
    template.to_csv(ROOT / "validation_predictions.csv", index=False)

    dec_out = pd.read_csv(DECEMBER_FILE)  # raw file, so dates and columns are written back unchanged
    dec_out["predicted_rate"] = predict_dollars(model, X_dec[FINAL_FEATURES]).round(2).to_numpy()
    check_december(dec_out)
    dec_out.to_csv(DECEMBER_FILE, index=False)

    p, d = template["predicted_rate"], dec_out["predicted_rate"]
    print(f"Validation: {len(p):,} predictions  min ${p.min():,.2f}  max ${p.max():,.2f}  mean ${p.mean():,.2f}")
    print("Validation rows using the fallback:", fallback_counts(validation, train))
    print(f"December:   {len(d)} predictions  min ${d.min():,.2f}  max ${d.max():,.2f}  mean ${d.mean():,.2f}")
    print("Wrote validation_predictions.csv and filled data/december_chart_inputs.csv")


if __name__ == "__main__":
    main()
