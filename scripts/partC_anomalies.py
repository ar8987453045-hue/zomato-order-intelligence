import os
import sys
sys.path.insert(0, ".")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.cleaning import clean_orders

os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)

# 1. Clean raw orders (deduplicates exact copies and fixes INR text values)
raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
clean, _ = clean_orders(raw)

truth = pd.read_csv("data/anomaly_truth.csv")
y_true = clean["order_id"].isin(truth["order_id"]).astype(int).to_numpy()
print(f"Cleaned orders: {len(clean)} | Truth anomalies present: {y_true.sum()} / {len(truth)}")

ANOM_COLS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]

prep = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
X = prep.fit_transform(clean[ANOM_COLS])

def score_detector(name, preds_01, anom_scores):
    return {
        "detector": name,
        "flagged": int(preds_01.sum()),
        "tp": int(((preds_01 == 1) & (y_true == 1)).sum()),
        "fp": int(((preds_01 == 1) & (y_true == 0)).sum()),
        "fn": int(((preds_01 == 0) & (y_true == 1)).sum()),
        "precision": round(float(precision_score(y_true, preds_01, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds_01, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds_01, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, anom_scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, anom_scores)), 4),
    }

# 2. Detector A: Univariate Z-score (> 3 SD)
z_all_score = np.max(np.abs(X), axis=1)
z_all_pred = (z_all_score > 3.0).astype(int)

z_basket_score = np.max(np.abs(X[:, :2]), axis=1)   # items & order_value_inr
z_basket_pred = (z_basket_score > 3.0).astype(int)

# 3. Detector B: Isolation Forest (unsupervised, contamination=0.01)
iforest = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
if_pred = (iforest.fit_predict(X) == -1).astype(int)
if_score = -iforest.score_samples(X)

# 4. Detector C: Local Outlier Factor (unsupervised, contamination=0.01)
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.01)
lof_pred = (lof.fit_predict(X) == -1).astype(int)
lof_score = -lof.negative_outlier_factor_

results = pd.DataFrame([
    score_detector("Z-score all 5 cols (>3)", z_all_pred, z_all_score),
    score_detector("Z-score basket (>3)", z_basket_pred, z_basket_score),
    score_detector("IsolationForest (c=0.01)", if_pred, if_score),
    score_detector("LOF (k=20, c=0.01)", lof_pred, lof_score),
])
print("\nAnomaly detection evaluation against data/anomaly_truth.csv:")
print(results.to_string(index=False))

# Inspect top 5 highest-scoring anomalies from Isolation Forest
clean["if_anomaly_flag"] = if_pred
clean["if_anomaly_score"] = np.round(if_score, 4)
clean["is_true_anomaly"] = y_true

top5 = clean.sort_values("if_anomaly_score", ascending=False)[
    ["order_id", "items", "order_value_inr", "distance_km", "if_anomaly_score", "is_true_anomaly"]
].head(5)
print("\nTop 5 Isolation Forest anomalies:")
print(top5.to_string(index=False))

# Save model pipeline and flagged rows
if_pipe = Pipeline([("prep", prep), ("iforest", iforest)])
joblib.dump(if_pipe, "models/anomaly_iforest.joblib")
clean[clean["if_anomaly_flag"] == 1].to_csv("experiments/detected_anomalies.csv", index=False)
results.to_csv("experiments/anomaly_comparison.csv", index=False)
print("\nSaved models/anomaly_iforest.joblib and experiments/detected_anomalies.csv.")