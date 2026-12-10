# Part C: Customer Segmentation, Anomaly Detection and Restaurant Recommendation

## Task 1 — Customer segmentation (`K = 2..7`, `n_init=10`, `random_state=42`)

Standardised `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share` from `data/customers.csv` (`1,800` customers). Dunn index is computed from its definition as `min inter-cluster Euclidean distance / max intra-cluster diameter`.

| `K` | WCSS (Inertia) | Dunn index |
|---:|---:|---:|
| 2 | 3587.04 | 0.1740 |
| **3** | **900.64** | **0.3342** |
| 4 | 811.79 | 0.0108 |
| 5 | 741.75 | 0.0138 |
| 6 | 702.15 | 0.0282 |
| 7 | 667.21 | 0.0282 |

- **Chosen `K = 3`:** WCSS drops steeply from `3587.04` (`K=2`) to **`900.64`** (`K=3`) and flattens for `K >= 4` (clear elbow at `3`), while the Dunn index peaks sharply at **`0.3342`** for `K=3` before collapsing to `0.0108–0.0282` when `K >= 4` splits cohesive clusters.

## Task 2 — Segment profiles (unscaled) and PCA

| Segment | Business name | Size | Mean / Median orders | Mean / Median order value (INR) | Mean / Median promo share | Mean / Median late-night share | Recommended marketing / ops action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | Late-Night Premium Spenders | 338 | 5.08 / 5.09 | 647.27 / 647.79 | 0.15 / 0.15 | 0.40 / 0.41 | Guarantee priority late-night rider supply and zero-surge VIP delivery after 22:00. |
| 1 | Occasional Budget Diners | 842 | 3.06 / 3.09 | 280.62 / 280.55 | 0.10 / 0.10 | 0.05 / 0.05 | Send low-minimum-spend combo nudges to lift monthly order frequency. |
| 2 | Frequent Promo Hunters | 620 | 9.01 / 9.00 | 421.31 / 422.26 | 0.45 / 0.45 | 0.10 / 0.10 | Shift from flat discounts to tiered loyalty milestones (e.g., reward on 10th order). |

### PCA explained-variance ratios and 2D cluster centroids

| Component | Explained-variance ratio | Cumulative |
|---|---:|---:|
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938678 |
| PC3 | 0.033699 | 0.972377 |
| PC4 | 0.027622 | 1.000000 |

- **Sum of ratios:** `1.000000` (within `1e-6`).
- **Components for `>= 95%` variance:** **`3`** components (`97.24%` cumulative variance; `2` components reach `93.87%`).

| Segment | `PC1` centroid | `PC2` centroid |
|---:|---:|---:|
| 0 | 1.4340 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.2700 |

- **PCA limitations:** Because PCA captures only linear combinations of features, it cannot separate curved or non-linear cluster boundaries directly. In addition, standardising and projecting onto two components mixes behavioural scales into abstract axes (`PC1`, `PC2`) that are harder for business teams to act on than unscaled medians and means.

## Task 3 — Anomaly detection on all cleaned orders (`11,960` rows, `120` true anomalies)

Missing numeric values were imputed with medians across `train + test` combined, then scored against `data/anomaly_truth.csv`.

| Method | Flagged | True positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score on `order_value_inr` (`\|z\| > 3`) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule on `order_value_inr` | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (5 features, `c=0.01`) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## Task 4 — Isolation Forest contamination sensitivity and deployment choice

| Contamination | Flagged | True positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| `0.005` | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| **`0.010`** | **120** | **117** | **0.9750** | **0.9750** | **0.9750** |
| `0.020` | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Judging from the table, I would deploy **`IsolationForest (contamination=0.01)`** (`0.9750` precision, recall, and F1) rather than relying solely on a univariate cutoff. While `|z| > 3` on `order_value_inr` scored `1.0000` here because the `120` injected orders (`₹14k–₹40k`) sit far from normal baskets, a z-score rule fails under **strong skew** (present here: Part A measured `order_value_inr` skewness at **`10.5761`**) and **masking**, where extreme clusters inflate the mean and standard deviation so moderate or multi-feature anomalies (`items` vs. `order_value_inr`) slip below `3` SDs.

## Task 5 — Item-based collaborative filtering (`data/interactions.csv`)

- **Matrix sparsity:** **`91.7832%`** (`2,996` users × `80` restaurants, `19,694` ratings).
- **Neighbour rule:** Mean-centred item-item cosine similarity on the `80%` training split (`seed=42`), predicting using up to the **top 10 positively similar (`> 0`) rated neighbours** (ties broken by smaller `restaurant_id`).
- **Held-out test RMSE (`20%` split):**
  - **Global-mean baseline RMSE:** `1.1751`
  - **Item-based CF RMSE:** **`1.0055`**
- **Why item-based CF wins:** Even with `91.78%` sparsity, each of the `80` restaurants averages ~200 training ratings across overlapping users, giving stable positive cuisine correlations that recover personal taste where a single global mean (`3.x`) fails.

### Refitted Top-5 recommendations (fitted on all `interactions.csv`, already-rated items excluded)

| User | Rated count | Top-5 recommended `(restaurant_id, predicted_rating)` |
|---:|---:|---|
| 1 | 7 | `(71, 2.469076)`, `(58, 2.343936)`, `(56, 2.288605)`, `(46, 2.282392)`, `(6, 2.278685)` |
| 2 | 6 | `(42, 4.781524)`, `(68, 4.723649)`, `(10, 4.698831)`, `(8, 4.680101)`, `(59, 4.644614)` |
| 3 | 3 | `(1, 4.000000)`, `(11, 4.000000)`, `(12, 4.000000)`, `(13, 4.000000)`, `(14, 4.000000)` |