import sys, os
sys.path.insert(0, ".")
import pandas as pd
from src.cleaning import clean_orders

os.makedirs("reports", exist_ok=True)

# ---- load raw data (keep text "NA" as text, only empty cells are missing) ----
raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

# ---- task 2: clean and log ----
clean, log = clean_orders(raw)


def to_markdown(table):
    """Turn a DataFrame into a Markdown table string (no extra library)."""
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write("# Part A: Data foundation and statistical audit\n\n")
    f.write("## Cleaning log\n\n")
    f.write(to_markdown(log) + "\n")

# ---- task 3: assertion checks (they stop the script loudly if anything is wrong) ----
assert not clean.duplicated().any(), "duplicate rows remain"

expected_cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
assert set(clean["city"].unique()) == expected_cities, "city has unexpected values"

assert (clean["items"] >= 1).all(), "items must be at least 1"
assert (clean["distance_km"].dropna() > 0).all(), "distance_km must be positive"

assert clean["order_ts"].notna().all(), "some order_ts failed to parse"
assert clean["order_ts"].min() >= pd.Timestamp("2026-01-01 00:00"), "date too early"
assert clean["order_ts"].max() <= pd.Timestamp("2026-04-30 23:59"), "date too late"

assert pd.api.types.is_numeric_dtype(clean["order_value_inr"]), "order_value_inr not numeric"

print("All assertions passed. Clean row count:", len(clean))