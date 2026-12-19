"""Feature engineering shared by training, validation and December predictions."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
HISTORY_KEYS = {"route": ["pickup", "delivery"], "pickup": ["pickup"], "delivery": ["delivery"]}

FEATURES = [
    "distance", "log_distance", "equipment", "weight", "weight_was_missing",
    "market_index", "quote_signal", "day_of_week",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "route_rpm", "pickup_rpm", "delivery_rpm", "route_loads",
]


def rate_per_mile(df):
    return df["posted_rate"] / df["distance"]


def fit_history(train):
    """Median rate per mile per route, pickup city, delivery city and equipment (training rows only)."""
    rpm = rate_per_mile(train)
    history = {name: rpm.groupby([train[k] for k in keys]).agg(["median", "size"])
               for name, keys in HISTORY_KEYS.items()}
    history["equipment"] = rpm.groupby(train["equipment"]).median()
    return history


def apply_history(df, history):
    """Add route/city median rate per mile; unseen keys fall back to the equipment median."""
    out = pd.DataFrame(index=df.index)
    fallback = df["equipment"].map(history["equipment"])
    for name, keys in HISTORY_KEYS.items():
        idx = pd.MultiIndex.from_frame(df[keys]) if len(keys) > 1 else pd.Index(df[keys[0]])
        stats = history[name].reindex(idx)
        out[f"{name}_rpm"] = stats["median"].to_numpy()
        if name == "route":
            out["route_loads"] = stats["size"].fillna(0).to_numpy()
    rpm_cols = [f"{name}_rpm" for name in HISTORY_KEYS]
    out[rpm_cols] = out[rpm_cols].apply(lambda col: col.fillna(fallback))
    return out


def oof_history(train, n_splits=5, seed=0):
    """Out-of-fold history features for training rows, so no row sees its own price."""
    parts = []
    for fit_idx, apply_idx in KFold(n_splits, shuffle=True, random_state=seed).split(train):
        history = fit_history(train.iloc[fit_idx])
        parts.append(apply_history(train.iloc[apply_idx], history))
    return pd.concat(parts).loc[train.index]


def build_features(df, history_features):
    """Model input table from a cleaned frame plus its history features."""
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT)
    for col in ["weight", "weight_was_missing", "market_index", "quote_signal",
                "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        X[col] = df[col]
    X["day_of_week"] = df["date"].dt.dayofweek
    X = X.join(history_features)
    return X[FEATURES]
