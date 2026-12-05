# Part C, Task 3: Restaurant Recommender

## 1. Data and evaluation split

- **Dataset:** `data/interactions.csv` (`19,694` ratings, `2,996` users × `80` restaurants, **`91.78%` sparse**). Note: `user_id` is a separate rating-panel ID and is not linked to `customers.csv`.
- **Train/test split:** Held out `20%` of ratings per user (for users with `>= 3` ratings): `15,776` training ratings and `3,918` test ratings across `2,895` users.
- **Metrics:** Rating accuracy (`RMSE`, `MAE`) and Top-5 recommendation quality for liked test items (`rating >= 4`): `Precision@5`, `Recall@5`, and `HitRate@5` (already-rated training items masked out).

## 2. Model comparison

| Model | Test RMSE | Test MAE | Precision@5 | Recall@5 | HitRate@5 |
|---|---:|---:|---:|---:|---:|
| Bias baseline (user + item) | 1.2601 | 1.0533 | 0.0160 | 0.0729 | 0.0791 |
| `TruncatedSVD (k=3)` | 1.2102 | 1.0039 | 0.0369 | 0.1718 | 0.1819 |
| `TruncatedSVD (k=5)` | 1.2139 | 1.0074 | 0.0311 | 0.1446 | 0.1538 |
| `TruncatedSVD (k=10)` | 1.2195 | 1.0122 | 0.0344 | 0.1564 | 0.1722 |
| `TruncatedSVD (k=15)` | 1.2270 | 1.0191 | 0.0271 | 0.1239 | 0.1318 |
| **Item-CF (cosine similarity)** | **0.9747** | **0.7558** | **0.0385** | **0.1738** | **0.1863** |

## 3. Key findings

- Among `TruncatedSVD` ranks, **`k=3`** performed best (`1.2102` RMSE, `0.1819` HitRate@5), recovering the underlying 3-group cuisine structure while higher ranks (`k=10, 15`) overfit sparse noise.
- **`Item-CF` won across every metric** (`0.9747` RMSE, `2.35×` higher `HitRate@5` than the bias baseline) because dividing by observed weights prevents the `91.8%` zero-fill shrinkage that affects single-pass SVD.
- **Saved artifacts:** `models/recommender_svd.joblib` and `experiments/recommender_comparison.csv`.