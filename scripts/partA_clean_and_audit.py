import sys, os
sys.path.insert(0, ".")
import pandas as pd
import numpy as np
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

from src.cleaning import split_orders, flag_outliers, impute_train_test

# ---- task 4: split BEFORE any statistics ----
train, test = split_orders(clean)
train, test = flag_outliers(train, test)
print("train/test sizes:", len(train), len(test))
print("outliers train/test:", int(train["is_outlier"].sum()), int(test["is_outlier"].sum()))

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

train_imp, test_imp = impute_train_test(train, test)
cols = ["distance_km", "prep_time_min", "rider_load", "weather"]
assert train_imp[cols].isna().sum().sum() == 0, "train still has missing values"
assert test_imp[cols].isna().sum().sum() == 0, "test still has missing values"
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
print("Saved train, test, train_imputed, test_imputed")

with open("reports/partA_data_audit.md", "a", encoding="utf-8") as f:
    f.write("\n## Split and imputation\n\n")
    f.write("All statistics (outlier fences, medians, mode) are learned from the "
            "training set only and applied to both sets. The test set is never "
            "used to compute any statistic.\n\n")
    f.write(f"- Train rows: {len(train)}\n- Test rows: {len(test)}\n")
    f.write(f"- Outliers flagged: train {int(train['is_outlier'].sum())}, "
            f"test {int(test['is_outlier'].sum())}\n")

print("All assertions passed. Clean row count:", len(clean))

# ================= task 5: merge with restaurants and customers =================
tr = pd.read_csv("data/train_imputed.csv")
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])   # avoid duplicate city column

m = tr.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
assert (m["_merge_restaurant"] != "left_only").all(), "orders without a restaurant"
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_customer"] != "left_only").all(), "orders without a customer"
assert len(m) == len(tr), "merge changed the number of rows"

# (a) mean delivery time, order count, cancellation rate by city and weather
tab_a = (m.groupby(["city", "weather"])
           .agg(mean_delivery_min=("delivery_time_min", "mean"),
                orders=("order_id", "count"),
                cancel_rate=("cancelled", "mean"))
           .reset_index())

# (b) percentage of orders above 60 minutes, per city
tab_b = (m.assign(over60=m["delivery_time_min"] > 60)
           .groupby("city")["over60"].mean().mul(100)
           .rename("pct_over_60").reset_index())

print(tab_a.round(3))
print(tab_b.round(3))

# ================= task 6: the same two tables with NumPy =================
d = m["delivery_time_min"].to_numpy()
c = m["city"].to_numpy()
w = m["weather"].to_numpy()

cities = np.unique(c)                                # sorted city names
weathers = np.array(["clear", "rain", "heavy_rain"])

city_mask = (c[:, None] == cities[None, :]).astype(float)       # n x 5 table of 0/1
weather_mask = (w[:, None] == weathers[None, :]).astype(float)  # n x 3 table of 0/1

# (a) percentage of orders per city with delivery above 60
over60 = (d > 60).astype(float)
np_pct = (city_mask * over60[:, None]).sum(axis=0) / city_mask.sum(axis=0) * 100

# (b) 5 x 3 matrix of mean delivery time by city and weather
sums = (city_mask * d[:, None]).T @ weather_mask      # total minutes per cell
counts = city_mask.T @ weather_mask                   # orders per cell
np_matrix = sums / counts

# compare with pandas
pd_pct = tab_b.set_index("city").loc[cities, "pct_over_60"].to_numpy()
pd_matrix = (tab_a.pivot(index="city", columns="weather", values="mean_delivery_min")
                  .loc[cities, weathers].to_numpy())

diff_pct = np.abs(np_pct - pd_pct).max()
diff_matrix = np.abs(np_matrix - pd_matrix).max()
assert diff_pct < 1e-6 and diff_matrix < 1e-6, "NumPy and pandas disagree"
print("Max difference, percentages:", diff_pct)
print("Max difference, matrix:", diff_matrix)

# ---- write both tables to the report ----
with open("reports/partA_data_audit.md", "a", encoding="utf-8") as f:
    f.write("\n## Merged training data: summary tables\n\n")
    f.write("### Mean delivery time, orders and cancellation rate by city and weather\n\n")
    f.write(to_markdown(tab_a.round(3)) + "\n\n")
    f.write("### Percentage of orders with delivery time above 60 minutes, by city\n\n")
    f.write(to_markdown(tab_b.round(3)) + "\n\n")
    f.write(f"NumPy check: maximum difference from pandas was {diff_pct:.2e} (percentages) "
            f"and {diff_matrix:.2e} (matrix).\n")

    from scipy.stats import skew

# ================= task 7: exploratory analysis (training set only) =================
eda = pd.read_csv("data/train_imputed.csv")

sk_delivery = skew(eda["delivery_time_min"])
sk_value = skew(eda["order_value_inr"])
sk_value_log = skew(np.log1p(eda["order_value_inr"]))
sk_delivery_log = skew(np.log1p(eda["delivery_time_min"]))

skew_table = pd.DataFrame({
    "variable": ["delivery_time_min", "order_value_inr"],
    "skew_before_log": [round(sk_delivery, 3), round(sk_value, 3)],
    "skew_after_log": [round(sk_delivery_log, 3), round(sk_value_log, 3)],
})
print(skew_table)

# the three features most correlated with delivery_time_min (absolute value)
numeric = eda.select_dtypes(include="number").drop(columns=["order_id", "customer_id"])
corr = numeric.corr()["delivery_time_min"].drop("delivery_time_min")
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
top3_table = pd.DataFrame({"feature": top3.index, "correlation": top3.round(3).values})
print(top3_table)

# ---- data-quality table: counts computed from the RAW file ----
raw_dq = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
raw_nodup = raw_dq.drop_duplicates(keep="first")

n_items0 = int((raw_nodup["items"] == 0).sum())
n_dist_neg = int((raw_nodup["distance_km"] < 0).sum())
n_impossible = int(((raw_nodup["items"] == 0) | (raw_nodup["distance_km"] < 0)).sum())
n_na_text = int((raw_nodup["weather"] == "NA").sum())
n_missing = int(raw_nodup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum())
n_dates_dmy = int(raw_nodup["order_ts"].astype(str).str.contains("/", regex=False).sum())
n_city_dirty = int((~raw_nodup["city"].isin(
    ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"])).sum())
n_value_text = int(raw_nodup["order_value_inr"].astype(str).str.startswith("INR").sum())
n_dups = len(raw_dq) - len(raw_nodup)

outside_window = int(((clean["order_ts"] < pd.Timestamp("2026-01-01 00:00")) |
                      (clean["order_ts"] > pd.Timestamp("2026-04-30 23:59"))).sum())

dq_table = pd.DataFrame({
    "dimension": ["accuracy", "completeness", "consistency", "timeliness"],
    "defect_found": [
        f"impossible values: items=0 ({n_items0} rows), distance_km<0 ({n_dist_neg} rows)",
        f"missing numeric values ({n_missing} cells) and text 'NA' in weather ({n_na_text} rows)",
        f"dd/mm/YYYY dates ({n_dates_dmy} rows), dirty city text ({n_city_dirty} rows), "
        f"values stored as text ({n_value_text} rows), duplicate rows ({n_dups})",
        "timestamps outside 1 Jan to 30 Apr 2026 or in the future",
    ],
    "rows_affected": [n_impossible, n_na_text, n_dates_dmy + n_city_dirty + n_value_text + n_dups,
                      outside_window],
    "fixed_by": [
        "cleaning step 4 (remove impossible rows)",
        "step 2 (text NA to missing) and train-only median/mode imputation",
        "steps 1, 2 and 3 (duplicates, city text, types and dates)",
        "none needed: none found (0 rows is a valid result)",
    ],
})
print(dq_table)

with open("reports/partA_data_audit.md", "a", encoding="utf-8") as f:
    f.write("\n## Exploratory analysis (training set only)\n\n")
    f.write("### Skewness before and after a log transform\n\n")
    f.write(to_markdown(skew_table) + "\n\n")
    f.write("### Three features most correlated with delivery_time_min\n\n")
    f.write(to_markdown(top3_table) + "\n\n")
    f.write("### Data-quality table\n\n")
    f.write(to_markdown(dq_table) + "\n")