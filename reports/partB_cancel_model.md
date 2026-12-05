## 3. Tuning, calibration, and threshold choice

- **Best `XGBClassifier` params (`RandomizedSearchCV`, 20 configs, `average_precision`):** `n_estimators=300`, `max_depth=2`, `learning_rate=0.05`, `subsample=0.9`, `colsample_bytree=0.8`, `min_child_weight=1`.
- **Probability calibration (OOF Brier score):** Unweighted tuned XGBoost achieved **`0.0541`**, whereas `scale_pos_weight=14.28` distorted probabilities (`0.1560` Brier score).
- **Threshold tuning (OOF probabilities):** Moving the threshold from `0.50` (`F1 = 0.1020`, `recall = 0.0559`) to **`0.20`** maximized F1 at **`0.3208`** (`precision = 0.3158`, `recall = 0.3259`, flagging `6.75%` of orders).

## 4. Final locked test evaluation and saved artifact

Evaluated once on `data/test.csv` (`2,392` rows, `157` cancellations) using threshold `0.20`:

- **ROC-AUC:** `0.8044` | **PR-AUC:** `0.3511` | **Brier score:** `0.0516`
- **Accuracy:** `0.9089` | **Precision:** `0.3315` | **Recall:** `0.3822` | **F1:** `0.3550`
- **Confusion matrix (`[[TN, FP], [FN, TP]]`):** `[[2114, 121], [97, 60]]`
- **Saved artifacts:** `models/cancel_model.joblib`, `models/cancel_model_meta.json`, and `experiments/cancel_experiments.csv`.
