# Model Cards & System Verification

## 1. Delivery-Time (ETA) Predictor (`models/eta_model.joblib`)
- **Model:** `Lasso(alpha=0.01)` inside a full leak-free `Pipeline` (`build_features` + `make_preprocessor(drop_first=True)`).
- **Performance (locked test set, 2,392 rows):** RMSE **`4.910` min** (`66.71%` below the `14.750` min baseline; beats the `10.325` min target), MAE `3.537` min, mean bias `-0.041` min.
- **Intended use & assumptions:** Real-time ETA estimation at order acceptance. Assumes `prep_time_min` (kitchen estimate) and `rider_load` are available at prediction time.
- **Limitations:** Missing `distance_km` (`13.764` min RMSE) and missing `weather` (`+1.822` min bias) increase error when imputed with training medians/modes.

## 2. Order Cancellation Classifier (`models/cancel_model.joblib` & `models/cancel_nn.pt`)
- **Production champion:** Tuned `XGBClassifier` (`n_estimators=300`, `max_depth=2`, `learning_rate=0.05`, `subsample=0.9`, `colsample_bytree=0.8`).
- **Challenger model:** PyTorch `CancelMLP` (`32 → 64 → 32 → 1`, `models/cancel_nn.pt`), early-stopped at epoch 9.
- **Performance (locked test set, threshold `0.20`):**
  - XGBoost: ROC-AUC **`0.8044`**, PR-AUC **`0.3511`**, Brier **`0.0516`**, Precision `0.3315`, Recall `0.3822`, F1 **`0.3550`**.
  - PyTorch MLP: ROC-AUC `0.7974`, PR-AUC `0.3282`, Brier `0.0542`, Precision `0.2874`, Recall `0.4522`, F1 `0.3515`.
- **Limitations:** Trained on `6.54%` positive prevalence; threshold `0.20` should be re-tuned if business cost of false alarms vs. missed cancellations changes.

## 3. Unsupervised & Recommender Models (`models/customer_kmeans.joblib`, `anomaly_iforest.joblib`, `recommender_svd.joblib`)
- **Segmentation:** `StandardScaler + KMeans(k=3)` achieved Silhouette **`0.7057`** (`ARI = 1.0000` with Agglomerative Clustering), separating Occasional Budget Diners (`46.8%`), Frequent Promo Hunters (`34.4%`), and Late-Night Premium Spenders (`18.8%`).
- **Anomaly Detection:** `IsolationForest(contamination=0.01)` achieved Precision `0.9833`, Recall `0.9833`, F1 **`0.9833`**, PR-AUC `0.9995` against `data/anomaly_truth.csv`.
- **Recommender:** On `91.78%` sparse ratings, `Item-CF (cosine similarity)` led with `0.9747` RMSE (`0.1863` HitRate@5), while `TruncatedSVD (k=3)` achieved `1.2102` RMSE (`0.1819` HitRate@5). Unseen users fall back safely to top-rated popular restaurants.

## 4. Support Ticket Router & Policy RAG (`models/ticket_classifier.joblib`, `src/rag.py`)
- **Ticket Classifier:** `TF-IDF (1–2 gram) + LogisticRegression` achieved **`1.0000` Accuracy** and **`1.0000` Macro F1** on 120 held-out tickets across 6 categories.
- **Policy RAG:** `Hybrid + Domain Synonyms` achieved **`1.0000` Recall@1 / Recall@3 / MRR@3** on the 16-question `golden_set.json`.
- **Guardrails (`guardrails/safety.py`):** Redacts phone numbers, emails, and card numbers; blocks prompt-injection phrases (`HTTP 400`); enforces order input bounds (`HTTP 422`); refuses out-of-scope policy questions below similarity thresholds without hallucinating.

## 5. Verification Log
- `python mlops/release_gate.py`: All 5 release gates **PASSED**.
- `python mlops/monitoring.py`: Feature PSI `0.0009`–`0.0031`, Prediction PSI `0.0043` (all **OK**).
- `pytest -v`: **5/5 tests PASSED**.