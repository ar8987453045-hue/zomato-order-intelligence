import sys
sys.path.insert(0, ".")

import pandas as pd
from src.cleaning import clean_orders


def test_clean_orders_fixes_dirt():
    sample = pd.DataFrame([
        {
            "order_id": 1, "customer_id": 1, "restaurant_id": 1,
            "order_ts": "15/01/2026 19:30", "city": " bangalore ",
            "items": 2, "order_value_inr": "INR 1,240", "distance_km": 3.5,
            "prep_time_min": 15.0, "rider_load": 1, "weather": "NA",
            "payment_mode": "upi", "promo_used": 0,
            "delivery_time_min": 38.0, "cancelled": 0, "refund_issued": 0,
        },
        {
            "order_id": 1, "customer_id": 1, "restaurant_id": 1,
            "order_ts": "15/01/2026 19:30", "city": " bangalore ",
            "items": 2, "order_value_inr": "INR 1,240", "distance_km": 3.5,
            "prep_time_min": 15.0, "rider_load": 1, "weather": "NA",
            "payment_mode": "upi", "promo_used": 0,
            "delivery_time_min": 38.0, "cancelled": 0, "refund_issued": 0,
        },
        {
            "order_id": 2, "customer_id": 2, "restaurant_id": 1,
            "order_ts": "2026-01-16 12:00", "city": "MUMBAI",
            "items": 0, "order_value_inr": 250, "distance_km": 2.0,
            "prep_time_min": 12.0, "rider_load": 0, "weather": "clear",
            "payment_mode": "card", "promo_used": 1,
            "delivery_time_min": 25.0, "cancelled": 0, "refund_issued": 0,
        },
    ])
    clean, log = clean_orders(sample)
    assert len(clean) == 1
    assert clean.loc[0, "city"] == "Bengaluru"
    assert clean.loc[0, "order_value_inr"] == 1240.0
    assert pd.isna(clean.loc[0, "weather"])
    assert pd.api.types.is_datetime64_any_dtype(clean["order_ts"])
    assert len(log) == 5


def test_train_test_split_has_no_overlap():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    assert len(train) == 9568
    assert len(test) == 2392
    assert set(train["order_id"]).isdisjoint(set(test["order_id"]))