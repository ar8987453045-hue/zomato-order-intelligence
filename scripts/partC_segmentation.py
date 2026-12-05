import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)
os.makedirs("reports", exist_ok=True)

cust = pd.read_csv("data/customers.csv")
FEAT_COLS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]

print(f"Customers loaded: {len(cust)} rows")
print("Summary stats:")
print(cust[FEAT_COLS].describe().round(2))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(cust[FEAT_COLS])

# 1. Elbow + Silhouette sweep for k = 2..8
k_rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=20, random_state=42)
    labels = km.fit_predict(X_scaled)
    k_rows.append({
        "k": k,
        "inertia": round(float(km.inertia_), 1),
        "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
    })

k_df = pd.DataFrame(k_rows)
print("\nK-Means sweep (Elbow inertia & Silhouette score):")
print(k_df.to_string(index=False))

best_k = int(k_df.loc[k_df["silhouette"].idxmax(), "k"])
print(f"\nBest k by Silhouette score: k = {best_k}")

# 2. Fit final K-Means pipeline and compare with Agglomerative Clustering
km_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("kmeans", KMeans(n_clusters=best_k, n_init=20, random_state=42)),
])
cust["cluster"] = km_pipe.fit_predict(cust[FEAT_COLS])

agg_labels = AgglomerativeClustering(n_clusters=best_k).fit_predict(X_scaled)
ari = adjusted_rand_score(cust["cluster"], agg_labels)
agg_sil = silhouette_score(X_scaled, agg_labels)
print(f"Agglomerative (k={best_k}) Silhouette: {agg_sil:.4f} | Agreement with K-Means (ARI): {ari:.4f}")

# 3. PCA check (2 components)
pca = PCA(n_components=2, random_state=42)
pca.fit(X_scaled)
loadings = pd.DataFrame(pca.components_.T, index=FEAT_COLS, columns=["PC1", "PC2"]).round(3)
print(f"\nPCA explained variance ratio: PC1={pca.explained_variance_ratio_[0]:.3f}, "
      f"PC2={pca.explained_variance_ratio_[1]:.3f}, total={pca.explained_variance_ratio_.sum():.3f}")
print("PCA loadings:")
print(loadings)

# 4. Profile clusters in original business units
profile = (
    cust.groupby("cluster")
    .agg(
        count=("customer_id", "size"),
        share_pct=("customer_id", lambda s: round(100.0 * len(s) / len(cust), 1)),
        monthly_orders=("monthly_orders", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        promo_share=("promo_share", "mean"),
        late_night_share=("late_night_share", "mean"),
    )
    .round(2)
    .reset_index()
)
print("\nCluster profiles (original units):")
print(profile.to_string(index=False))

# Check if clusters differ by city (expect roughly uniform across cities)
city_pct = pd.crosstab(cust["cluster"], cust["city"], normalize="index").mul(100).round(1)
print("\nCity distribution (%) within each cluster:")
print(city_pct)

# 5. Save pipeline and segmented customers
joblib.dump(km_pipe, "models/customer_kmeans.joblib")
cust.to_csv("experiments/customer_segments.csv", index=False)
print("\nSaved models/customer_kmeans.joblib and experiments/customer_segments.csv.")