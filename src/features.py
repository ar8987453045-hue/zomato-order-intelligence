import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_REST_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "restaurants.csv")
_REST = pd.read_csv(_REST_PATH)

NUM_COLS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load",
            "promo_used", "rating", "avg_prep_min", "price_tier",
            "hour_sin", "hour_cos", "is_peak", "freq_count", "dist_x_rain"]
CAT_COLS = ["city", "weather", "payment_mode", "cuisine", "dist_band"]


def build_features(df, freq_counts):
    """Turn raw orders into model features. freq_counts comes from TRAINING data only."""
    df = df.copy()

    # (a) join restaurant details
    df = df.merge(_REST, on="restaurant_id", how="left")

    # (b) hour and peak flag (19 to 21 inclusive)
    hour = pd.to_datetime(df["order_ts"]).dt.hour
    df["is_peak"] = ((hour >= 19) & (hour <= 21)).astype(int)

    # (c) cyclical hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # (d) frequency encoding from the training counts (unseen restaurant -> 0)
    df["freq_count"] = df["restaurant_id"].map(freq_counts).fillna(0)

    # (e) interaction feature and binned feature
    is_rain = df["weather"].isin(["rain", "heavy_rain"]).astype(int)
    df["dist_x_rain"] = df["distance_km"] * is_rain
    band = pd.cut(df["distance_km"], bins=[-np.inf, 2, 5, 8, np.inf],
                  labels=["short", "medium", "long", "very_long"])
    df["dist_band"] = band.astype(object).where(band.notna(), "unknown")

    return df[NUM_COLS + CAT_COLS]


def make_preprocessor(drop_first=True):
    """Impute, scale numbers and one-hot encode categories. Fitted on training data only."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(drop="first" if drop_first else None,
                                          handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUM_COLS), ("cat", cat, CAT_COLS)])