# Part C, Task 1: Customer Segmentation

## 1. Approach and preprocessing

- **Dataset:** `data/customers.csv` (`1,800` customers).
- **Features clustered:** `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (standardized with `StandardScaler` so high-magnitude rupee values do not dominate `0–1` shares). `customer_id` and `city` were excluded from distance calculations.

## 2. Choosing `k` and cluster stability

| `k` | Inertia (Elbow) | Silhouette score |
|---:|---:|---:|
| 2 | 3587.0 | 0.5319 |
| **3** | **900.6** | **0.7057** |
| 4 | 811.8 | 0.4637 |
| 5 | 741.8 | 0.2998 |
| 6 | 702.0 | 0.2884 |
| 7 | 667.2 | 0.2832 |
| 8 | 631.8 | 0.1824 |

- **Optimal `k = 3`:** Clear elbow in inertia and highest Silhouette score (`0.7057`).
- **Stability check:** `AgglomerativeClustering(n_clusters=3)` achieved the identical Silhouette (`0.7057`) and **`ARI = 1.0000`** agreement with K-Means.
- **PCA (`2` components):** Captures **`93.9%`** of variance (`PC1 = 53.4%`, `PC2 = 40.5%`). `PC1` loads positively on overall order volume and spend; `PC2` separates high-value late-night spenders (`+0.611` `late_night_share`, `+0.427` `avg_order_value_inr`) from frequent promo hunters (`-0.520` `promo_share`, `-0.417` `monthly_orders`).

## 3. Customer personas (original units)

| Cluster | Persona | Count (%) | Monthly orders | Avg order value (INR) | Promo share | Late-night share |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Occasional Budget Diners | 842 (46.8%) | 3.06 | 280.62 | 0.10 | 0.05 |
| 2 | Frequent Promo Hunters | 620 (34.4%) | 9.01 | 421.31 | 0.45 | 0.10 |
| 0 | Late-Night Premium Spenders | 338 (18.8%) | 5.08 | 647.27 | 0.15 | 0.40 |

- **City check:** Each cluster makes up roughly `14%–22%` per city, confirming the segments reflect ordering behavior rather than geography.
- **Saved artifacts:** `models/customer_kmeans.joblib` and `experiments/customer_segments.csv`.