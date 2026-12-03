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