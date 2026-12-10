import os
import sys
sys.path.insert(0, ".")

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, mean_squared_error, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# ==============================================================================
# TASKS 1 & 2: SEGMENTATION (K=2..7, WCSS, Dunn Index, Profiles, PCA)
# ==============================================================================
cust = pd.read_csv("data/customers.csv")
SEG_COLS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]

scaler = StandardScaler()
X_seg = scaler.fit_transform(cust[SEG_COLS])
D = cdist(X_seg, X_seg, metric="euclidean")

def dunn_index(dist_mat, labels):
    ks = np.unique(labels)
    max_intra = max(dist_mat[np.ix_(labels == k, labels == k)].max() for k in ks)
    min_inter = min(
        dist_mat[np.ix_(labels == i, labels == j)].min()
        for idx_i, i in enumerate(ks)
        for j in ks[idx_i + 1:]
    )
    return float(min_inter / max_intra)

print("=== TASK 1: K-Means K=2..7 (WCSS & Dunn Index) ===")
k_rows = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_seg)
    k_rows.append({
        "K": k,
        "wcss": round(float(km.inertia_), 2),
        "dunn_index": round(dunn_index(D, labels), 4),
    })
k_df = pd.DataFrame(k_rows)
print(k_df.to_string(index=False))

best_k = 3
km_final = KMeans(n_clusters=best_k, n_init=10, random_state=42)
cust["segment"] = km_final.fit_predict(X_seg)
joblib.dump(Pipeline([("scaler", scaler), ("kmeans", km_final)]), "models/customer_kmeans.joblib")

print("\n=== TASK 2: Segment Profiles (Unscaled Means & Medians) & PCA ===")
prof_mean = cust.groupby("segment")[SEG_COLS].agg(["count", "mean", "median"]).round(2)
for seg_id in sorted(cust["segment"].unique()):
    sub = cust[cust["segment"] == seg_id]
    print(f"Segment {seg_id}: n={len(sub)} | "
          f"means={{orders:{sub['monthly_orders'].mean():.2f}, val:{sub['avg_order_value_inr'].mean():.2f}, "
          f"promo:{sub['promo_share'].mean():.2f}, late:{sub['late_night_share'].mean():.2f}}} | "
          f"medians={{orders:{sub['monthly_orders'].median():.2f}, val:{sub['avg_order_value_inr'].median():.2f}, "
          f"promo:{sub['promo_share'].median():.2f}, late:{sub['late_night_share'].median():.2f}}}")

pca = PCA(n_components=4, random_state=42)
X_pca = pca.fit_transform(X_seg)
evr = pca.explained_variance_ratio_
assert abs(float(evr.sum()) - 1.0) < 1e-6, f"PCA sum mismatch: {evr.sum()}"
n_95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
print(f"\nPCA explained variance ratios: {[round(float(v), 6) for v in evr]} (sum={evr.sum():.6f})")
print(f"Components needed for 95% variance: {n_95}")

cust["PC1"] = X_pca[:, 0]
cust["PC2"] = X_pca[:, 1]
centroids_2d = cust.groupby("segment")[["PC1", "PC2"]].mean().round(4).reset_index()
print("2D PCA cluster centroids:")
print(centroids_2d.to_string(index=False))

# ==============================================================================
# TASKS 3 & 4: ANOMALY DETECTION ON ALL CLEANED ORDERS (train + test)
# ==============================================================================
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")
orders_all = pd.concat([train_df, test_df], ignore_index=True)
truth = pd.read_csv("data/anomaly_truth.csv")
y_anom = orders_all["order_id"].isin(truth["order_id"]).astype(int).to_numpy()

ANOM_COLS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
imp = SimpleImputer(strategy="median")
X_anom = pd.DataFrame(imp.fit_transform(orders_all[ANOM_COLS]), columns=ANOM_COLS)

val_train_skew = float(skew(train_df["order_value_inr"].dropna()))
val_all = X_anom["order_value_inr"].to_numpy()

def score_anom(name, preds):
    return {
        "method": name,
        "flagged": int(preds.sum()),
        "tp": int(((preds == 1) & (y_anom == 1)).sum()),
        "precision": round(float(precision_score(y_anom, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_anom, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_anom, preds, zero_division=0)), 4),
    }

# (a) Z-score on order_value_inr (|z| > 3)
z_val = (val_all - val_all.mean()) / val_all.std(ddof=0)
pred_z = (np.abs(z_val) > 3.0).astype(int)

# (b) IQR rule on order_value_inr
q1, q3 = np.percentile(val_all, [25, 75])
iqr = q3 - q1
pred_iqr = ((val_all < q1 - 1.5 * iqr) | (val_all > q3 + 1.5 * iqr)).astype(int)

# (c) Isolation Forest (c=0.01, seed=42) on 5 features
iso_01 = IsolationForest(contamination=0.01, random_state=42)
pred_iso_01 = (iso_01.fit_predict(X_anom) == -1).astype(int)
joblib.dump(Pipeline([("imp", imp), ("iforest", iso_01)]), "models/anomaly_iforest.joblib")

print(f"\n=== TASK 3: Anomaly Detection (all {len(orders_all)} cleaned orders, truth={y_anom.sum()}) ===")
print(f"Part A train order_value_inr skewness: {val_train_skew:.4f}")
anom_tbl = pd.DataFrame([
    score_anom("Z-score on order_value_inr (|z|>3)", pred_z),
    score_anom("IQR rule on order_value_inr", pred_iqr),
    score_anom("IsolationForest (5 feats, c=0.01)", pred_iso_01),
])
print(anom_tbl.to_string(index=False))

print("\n=== TASK 4: Isolation Forest Contamination Sensitivity ===")
sens_rows = []
for cont in [0.005, 0.01, 0.02]:
    iso = IsolationForest(contamination=cont, random_state=42)
    p = (iso.fit_predict(X_anom) == -1).astype(int)
    sens_rows.append(score_anom(f"IsolationForest (c={cont})", p))
print(pd.DataFrame(sens_rows).to_string(index=False))

# ==============================================================================
# TASK 5: ITEM-BASED COLLABORATIVE FILTERING (exact top-10 positive neighbors)
# ==============================================================================
inter = pd.read_csv("data/interactions.csv")
user_ids = sorted(inter["user_id"].unique())
item_ids = sorted(inter["restaurant_id"].unique())
sparsity = 1.0 - len(inter) / (len(user_ids) * len(item_ids))

test_int = inter.sample(frac=0.2, random_state=42)
train_int = inter.drop(test_int.index)

def fit_ibcf_matrices(df_ratings, all_users, all_items):
    R = df_ratings.pivot(index="user_id", columns="restaurant_id", values="rating").reindex(
        index=all_users, columns=all_items
    )
    g_mean = float(df_ratings["rating"].mean())
    u_means = R.mean(axis=1)
    R_cent = R.sub(u_means, axis=0).fillna(0.0)
    sim = pd.DataFrame(cosine_similarity(R_cent.T), index=all_items, columns=all_items)
    return R, u_means, R_cent, sim, g_mean

def predict_one(u, i, R, u_means, R_cent, sim, g_mean):
    if u not in R.index or np.isnan(u_means.loc[u]):
        return g_mean
    u_mean = float(u_means.loc[u])
    rated = R.columns[R.loc[u].notna()].tolist()
    pos_nbrs = [(float(sim.loc[j, i]), int(j)) for j in rated if j != i and sim.loc[j, i] > 0]
    if not pos_nbrs:
        return u_mean
    pos_nbrs.sort(key=lambda x: (-x[0], x[1]))
    top10 = pos_nbrs[:10]
    num = sum(s * float(R_cent.loc[u, j]) for s, j in top10)
    den = sum(s for s, _ in top10)
    return u_mean + (num / den)

R_tr, u_means_tr, R_cent_tr, sim_tr, g_mean_tr = fit_ibcf_matrices(train_int, user_ids, item_ids)
y_int_test = test_int["rating"].to_numpy()
pred_global = np.full(len(y_int_test), g_mean_tr)
pred_ibcf = np.array([
    predict_one(int(row.user_id), int(row.restaurant_id), R_tr, u_means_tr, R_cent_tr, sim_tr, g_mean_tr)
    for row in test_int.itertuples(index=False)
])

rmse_global = float(np.sqrt(mean_squared_error(y_int_test, pred_global)))
rmse_ibcf = float(np.sqrt(mean_squared_error(y_int_test, pred_ibcf)))
print(f"\n=== TASK 5: Item-Based Collaborative Filtering ===")
print(f"Matrix sparsity: {sparsity:.4%} ({len(user_ids)} users x {len(item_ids)} restaurants)")
print(f"Global-mean test RMSE: {rmse_global:.4f} | Item-based CF test RMSE: {rmse_ibcf:.4f}")

# Refit on ALL interactions.csv for final Top-5 recommendations (users 1, 2, 3)
R_all, u_means_all, R_cent_all, sim_all, g_mean_all = fit_ibcf_matrices(inter, user_ids, item_ids)
print("\nRefitted Top-5 recommendations (excluding already rated restaurants):")
for uid in [1, 2, 3]:
    already = set(inter[inter["user_id"] == uid]["restaurant_id"].tolist())
    cands = []
    for rid in item_ids:
        if rid in already:
            continue
        score = predict_one(uid, rid, R_all, u_means_all, R_cent_all, sim_all, g_mean_all)
        cands.append((round(score, 6), int(rid)))
    cands.sort(key=lambda x: (-x[0], x[1]))
    top5 = cands[:5]
    print(f"User {uid} (rated {len(already)}, mean={u_means_all.loc[uid]:.2f}): {[(rid, s) for s, rid in top5]}")