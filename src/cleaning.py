import pandas as pd

MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def _log(df, step_name, log):
    """Record the row count and total missing cells after a step."""
    missing = int(df[MISSING_COLS].isna().sum().sum())
    log.append({"step": step_name, "rows": len(df), "missing": missing})


def clean_orders(df):
    """Apply the 4 cleaning steps in order. Returns (clean_df, log_table)."""
    df = df.copy()          # never change the caller's data
    log = []
    _log(df, "raw", log)

    # Step 1: remove exact duplicate rows, keep the first occurrence
    df = df.drop_duplicates(keep="first")
    _log(df, "1 remove duplicates", log)

    # Step 2: standardise strings
    df["city"] = df["city"].str.strip().str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace("NA", pd.NA)
    _log(df, "2 standardise strings", log)

    # Step 3: correct types
    df["order_value_inr"] = (
        df["order_value_inr"].astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )
    ts = df["order_ts"].astype(str)
    is_dmy = ts.str.contains("/", regex=False)
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    parsed[~is_dmy] = pd.to_datetime(ts[~is_dmy], format="%Y-%m-%d %H:%M")
    parsed[is_dmy] = pd.to_datetime(ts[is_dmy], format="%d/%m/%Y %H:%M")
    df["order_ts"] = parsed
    _log(df, "3 correct types", log)

    # Step 4: remove impossible rows
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df[~bad].reset_index(drop=True)
    _log(df, "4 remove impossible rows", log)

    return df, pd.DataFrame(log)


from sklearn.model_selection import train_test_split


def flag_outliers(train, test):
    """Add is_outlier (1 = order_value_inr outside IQR fences).
    Fences come from the TRAINING set only and are applied to both."""
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train = train.copy()
    test = test.copy()
    for d in (train, test):
        d["is_outlier"] = ((d["order_value_inr"] < low) | (d["order_value_inr"] > high)).astype(int)
    return train, test


def impute_train_test(train, test):
    """Fill missing values using statistics learned on the training set only."""
    train = train.copy()
    test = test.copy()
    for col in ["distance_km", "prep_time_min", "rider_load"]:
        median = train[col].median()          # learned from train only
        train[col] = train[col].fillna(median)
        test[col] = test[col].fillna(median)  # same number reused on test
    mode = train["weather"].mode()[0]         # most common weather in train
    train["weather"] = train["weather"].fillna(mode)
    test["weather"] = test["weather"].fillna(mode)
    return train, test


def split_orders(clean):
    """80/20 split, seed 42, stratified on cancelled."""
    return train_test_split(clean, test_size=0.2, random_state=42,
                            stratify=clean["cancelled"])