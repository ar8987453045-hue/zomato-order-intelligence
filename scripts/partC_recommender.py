import os
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity

os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)

inter = pd.read_csv("data/interactions.csv")
rest = pd.read_csv("data/restaurants.csv")

user_ids = sorted(inter["user_id"].unique())
item_ids = sorted(inter["restaurant_id"].unique())
sparsity = 1.0 - len(inter) / (len(user_ids) * len(item_ids))
print(f"Interactions: {len(inter)} | Users: {len(user_ids)} | Restaurants: {len(item_ids)} | Sparsity: {sparsity:.4%}")

# 1. Per-user 80/20 train/test split (for users with >= 3 ratings so every test user has train history)
rng = np.random.default_rng(42)
test_indices = []
for uid, grp in inter.groupby("user_id"):
    if len(grp) >= 3:
        n_test = max(1, int(round(0.2 * len(grp))))
        chosen = rng.choice(grp.index.to_numpy(), size=n_test, replace=False)
        test_indices.extend(chosen.tolist())

test_mask = inter.index.isin(test_indices)
train_int = inter[~test_mask].copy()
test_int = inter[test_mask].copy()
print(f"Train ratings: {len(train_int)} | Test ratings: {len(test_int)} ({test_int['user_id'].nunique()} test users)")

# Build user x restaurant matrix from TRAIN only
R_df = train_int.pivot(index="user_id", columns="restaurant_id", values="rating").reindex(
    index=user_ids, columns=item_ids
)
u_to_idx = {u: idx for idx, u in enumerate(user_ids)}
i_to_idx = {i: idx for idx, i in enumerate(item_ids)}

global_mean = float(train_int["rating"].mean())
user_means = R_df.mean(axis=1).fillna(global_mean).to_numpy()
item_bias = (R_df.sub(user_means, axis=0)).mean(axis=0).fillna(0.0).to_numpy()

observed = R_df.notna().to_numpy().astype(float)
R_centered = R_df.sub(user_means, axis=0).fillna(0.0).to_numpy()

# 2. Evaluator for both rating RMSE/MAE and Top-K (K=5) ranking on liked test items (rating >= 4)
test_u_idx = test_int["user_id"].map(u_to_idx).to_numpy()
test_i_idx = test_int["restaurant_id"].map(i_to_idx).to_numpy()
test_y = test_int["rating"].to_numpy()

liked_test = test_int[test_int["rating"] >= 4].groupby("user_id")["restaurant_id"].apply(set).to_dict()

def eval_recommender(name, R_pred, k=5):
    preds = R_pred[test_u_idx, test_i_idx]
    rmse = float(np.sqrt(mean_squared_error(test_y, preds)))
    mae = float(mean_absolute_error(test_y, preds))

    precisions, recalls, hits = [], [], []
    for uid, rel_items in liked_test.items():
        u = u_to_idx[uid]
        scores = R_pred[u].copy()
        scores[observed[u] == 1.0] = -np.inf   # never recommend already-rated restaurants
        top_cols = np.argsort(scores)[::-1][:k]
        rec_items = {item_ids[c] for c in top_cols}
        n_hit = len(rec_items & rel_items)
        precisions.append(n_hit / k)
        recalls.append(n_hit / len(rel_items))
        hits.append(1.0 if n_hit > 0 else 0.0)

    return {
        "model": name,
        "test_rmse": round(rmse, 4),
        "test_mae": round(mae, 4),
        "precision_at_5": round(float(np.mean(precisions)), 4),
        "recall_at_5": round(float(np.mean(recalls)), 4),
        "hit_rate_at_5": round(float(np.mean(hits)), 4),
    }

rows = []

# Baseline: User mean + Restaurant bias
R_pred_bias = np.clip(user_means[:, None] + item_bias[None, :], 1.0, 5.0)
rows.append(eval_recommender("Bias baseline (user + item)", R_pred_bias))

# Matrix Factorization: TruncatedSVD across k = 3, 5, 10, 15
best_svd_rmse = np.inf
best_svd_bundle = None
for n_comp in [3, 5, 10, 15]:
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    U_k = svd.fit_transform(R_centered)
    R_pred_svd = np.clip(user_means[:, None] + U_k @ svd.components_, 1.0, 5.0)
    res = eval_recommender(f"TruncatedSVD (k={n_comp})", R_pred_svd)
    rows.append(res)
    if res["test_rmse"] < best_svd_rmse:
        best_svd_rmse = res["test_rmse"]
        best_svd_bundle = (n_comp, svd, R_pred_svd)

# Item-Based Collaborative Filtering (Cosine similarity)
item_sim = cosine_similarity(R_centered.T)
np.fill_diagonal(item_sim, 0.0)
denom = (observed @ np.abs(item_sim)) + 1e-8
R_pred_ibcf = np.clip(user_means[:, None] + (R_centered @ item_sim) / denom, 1.0, 5.0)
rows.append(eval_recommender("Item-CF (cosine similarity)", R_pred_ibcf))

rec_df = pd.DataFrame(rows)
print("\nRecommender evaluation (held-out test ratings):")
print(rec_df.to_string(index=False))

# 3. Sample qualitative check for User 1
best_k, best_svd, best_R_pred = best_svd_bundle
sample_uid = 1
u0 = u_to_idx[sample_uid]
liked_hist = (
    train_int[(train_int["user_id"] == sample_uid) & (train_int["rating"] >= 4)]
    .merge(rest, on="restaurant_id")
)
print(f"\nUser {sample_uid} liked cuisines in training history:",
      liked_hist["cuisine"].value_counts().to_dict())

scores0 = best_R_pred[u0].copy()
scores0[observed[u0] == 1.0] = -np.inf
top5_cols = np.argsort(scores0)[::-1][:5]
top5_recs = pd.DataFrame({
    "restaurant_id": [item_ids[c] for c in top5_cols],
    "pred_rating": [round(float(best_R_pred[u0, c]), 2) for c in top5_cols],
}).merge(rest[["restaurant_id", "cuisine", "rating", "price_tier"]], on="restaurant_id")

print(f"\nTop 5 recommendations for User {sample_uid} (TruncatedSVD k={best_k}):")
print(top5_recs.to_string(index=False))

# 4. Save recommender artifact and metrics
joblib.dump({
    "n_components": best_k,
    "svd": best_svd,
    "user_ids": user_ids,
    "item_ids": item_ids,
    "user_means": user_means,
    "R_pred": best_R_pred,
    "observed": observed,
}, "models/recommender_svd.joblib")
rec_df.to_csv("experiments/recommender_comparison.csv", index=False)
print("\nSaved models/recommender_svd.joblib and experiments/recommender_comparison.csv.")