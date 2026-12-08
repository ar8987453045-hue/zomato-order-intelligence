# Part B, Stage 2: Cancellation-Risk Classifier

## Task 9 — Framing and imbalance diagnostics

- **Positive class:** `cancelled == 1`.
- **Class counts:** Training set `9,568` orders (`626` cancelled, `6.5426%`; `8,942` completed); test set `2,392` orders (`157` cancelled, `6.5635%`; `2,235` completed).
- **Dummy ("never cancelled") baseline:** Test accuracy = `0.9344`; no-skill PR-AUC = `0.0656` (equal to the positive rate).
- **Why PR-AUC is preferred:** Accuracy is misleading because predicting "never cancelled" achieves `93.44%` accuracy while missing `100%` of cancellations, and ROC-AUC can look optimistic because the huge number of true negatives keeps the false-positive rate low even when false alarms overwhelm true flags. Precision-recall AUC focuses directly on the rare cancelled class and measures how cleanly positive predictions hold up as recall rises.

## Task 10 — Leakage audit and feature register

- **Leakage demonstration:** Training plain `LogisticRegression` once with `refund_issued` and `delivery_time_min` included gave a test ROC-AUC of **`0.9978`** because refunds and final delivery durations are post-outcome signals recorded only after an order finishes or cancels. Both columns are excluded from all subsequent models.

| Column | Decision | Reason |
|---|---|---|
| `order_id` | Excluded | Identifier with no predictive signal |
| `customer_id` | Excluded | Identifier |
| `cancelled` | Excluded | Target variable |
| `refund_issued` | Excluded | Post-outcome leak (issued mainly after cancellation) |
| `delivery_time_min` | Excluded | Post-outcome leak (unknown at order acceptance) |
| `order_ts` | Replaced | Converted to `is_peak`, `hour_sin`, `hour_cos` |
| `restaurant_id` | Replaced | Converted to training `freq_count` and restaurant metadata |
| `prep_time_min` | Kept | Treated as kitchen prep estimate available when order is placed |
| `rider_load` | Kept | Known at order-dispatch / assignment check |

## Task 11 — Logistic regression and confusion-matrix verification

- **Hand-verified metrics check:** Precision, recall, and F1 computed directly from `[[TN, FP], [FN, TP]]` matched `sklearn.metrics` within `1e-9`.
- **Default Logistic Regression (`threshold = 0.50`):**
  - Confusion matrix: `[[2228, 7], [142, 15]]`
  - Precision: `0.6818` | Recall: `0.0955` | F1: `0.1676`
- **Balanced Logistic Regression (`class_weight="balanced"`, `threshold = 0.50`):**
  - Confusion matrix: `[[1653, 582], [40, 117]]`
  - Precision: `0.1674` | Recall: `0.7452` | F1: `0.2734`

### Class prediction vs. predicted probability (first 5 test orders, default LR)

| `order_id` | `pred_class` (`0.50`) | `pred_prob` | `actual` |
|---:|---:|---:|---:|
| 100376 | 0 | 0.0212 | 0 |
| 105045 | 0 | 0.2289 | 0 |
| 105272 | 0 | 0.0095 | 0 |
| 104708 | 0 | 0.0077 | 0 |
| 101619 | 1 | 0.5426 | 1 |

Orders such as `105045` (`pred_prob = 0.2289`) carry over `3.5×` the baseline cancellation risk yet get predicted as `0` by the default `0.50` cutoff, showing why probabilities matter more than fixed `0.50` hard labels.

## Task 12 — Five-approach Stratified 5-Fold CV (`shuffle=True, random_state=42`)

| Approach | Precision | Recall | F1 | PR-AUC mean | PR-AUC std | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| LogReg (default) | 0.5029 | 0.0527 | 0.0946 | 0.2611 | 0.0379 | 0.7790 |
| LogReg (balanced) | 0.1529 | 0.6822 | 0.2497 | 0.2522 | 0.0344 | 0.7766 |
| LogReg + SMOTE (in-fold `imblearn`) | 0.1538 | 0.6886 | 0.2514 | 0.2530 | 0.0330 | 0.7740 |
| RandomForest (balanced) | 0.2520 | 0.3978 | 0.3078 | 0.2434 | 0.0333 | 0.7694 |
| **XGBoost (`scale_pos_weight`)** | **0.1684** | **0.6310** | **0.2658** | **0.2645** | **0.0273** | **0.7794** |

- **Selection note:** `XGBoost (scale_pos_weight)` has the highest mean CV PR-AUC (`0.2645 ± 0.0273`), though the lead over #2 `LogReg (default)` (`0.2611`) is `0.0034`—less than one fold standard deviation, so it is a near-tie statistically. Following the stated criterion, we proceed with **`XGBoost (scale_pos_weight)`**.

## Task 13 — Interpretable decision tree, pruning, and root Gini check

- **Unpruned `DecisionTreeClassifier` (Gini):** Train PR-AUC = `1.0000` | Test PR-AUC = `0.0762` (gap = `0.9238`, severe overfitting).
- **Pruned `DecisionTreeClassifier` (`max_depth=4`, `min_samples_leaf=20`):** Train PR-AUC = `0.2157` | Test PR-AUC = `0.2228` (gap = `-0.0071`, generalization restored).
- **Root Gini impurity assertion:** Hand formula `1 - (p0^2 + p1^2) = 0.122291610` matched `tree_.impurity[0] = 0.122291610` within `1e-9`.

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02 -> class: 0 (all leaves)
|   |   |--- num__order_value_inr >  0.02 -> class: 0 (all leaves)
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78 -> class: 0 (all leaves)
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07 -> class: 0
|   |   |   |--- num__order_value_inr >  -0.07 -> class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36 -> class: 0 (all leaves)
|   |--- num__rider_load >  0.36
|   |   |--- cat__weather_heavy_rain <= 0.50 -> class: 0 (all leaves)
|   |   |--- cat__weather_heavy_rain >  0.50 -> class: 1
```

## Task 14 — Threshold tuning by business cost (`FN = INR 120`, `FP = INR 15`)

- Swept `0.05` to `0.95` (step `0.01`) on training OOF probabilities for `XGBoost (scale_pos_weight)`.
- **Chosen threshold:** **`0.64`** (OOF expected cost = `INR 5,689.28` per 1,000 orders), saved to `models/cancel_threshold.json`.

| Test evaluation | Threshold | Cost (INR / 1,000 orders) | Precision | Recall | Confusion matrix `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---|
| Default cutoff | 0.50 | 5,813.13 | 0.1722 | 0.6561 | `[[1740, 495], [54, 103]]` |
| **Cost-tuned cutoff** | **0.64** | **5,148.41** | **0.2576** | **0.5414** | **`[[1990, 245], [72, 85]]`** |

- **Chosen model test ranking scores:** Test PR-AUC = **`0.3430`** | Test ROC-AUC = **`0.7932`**. Cost tuning cut expected operational cost by **INR 664.72 per 1,000 orders** compared with `0.50`.

## Task 15 — SHAP `TreeExplainer` explanations and additivity verification

### Top 5 global features by mean `|SHAP|`

| Rank | Feature | Mean `|SHAP|` (log-odds) |
|---:|---|---:|
| 1 | `num__rider_load` | 0.4613 |
| 2 | `num__order_value_inr` | 0.4312 |
| 3 | `num__distance_km` | 0.4221 |
| 4 | `cat__payment_mode_cod` | 0.4067 |
| 5 | `num__promo_used` | 0.2364 |

### Three individual test orders (additivity verified within `1.44e-06 < 1e-4`)

- **Highest risk (`order_id=107570`, prob `0.9558`, base `0.0822`, sum SHAP `+2.9916`, raw margin `3.0738`, diff `1.44e-06`):**
  Top contributions: `num__distance_km (+0.8195)`, `cat__weather_heavy_rain (+0.7338)`, `cat__payment_mode_cod (+0.5763)`.
  *Operations view:* This cash-on-delivery order faces a long delivery distance during heavy rain, pushing cancellation risk into critical territory and warranting an immediate confirmation call.
- **Median risk (`order_id=104066`, prob `0.2895`, base `0.0822`, sum SHAP `-0.9800`, raw margin `-0.8978`, diff `4.10e-07`):**
  Top contributions: `num__rider_load (-0.5351)`, `cat__payment_mode_cod (-0.3329)`, `num__freq_count (-0.2640)`.
  *Operations view:* Low rider workload, digital (non-COD) payment, and a well-established restaurant pull this order comfortably below the `0.64` alert cutoff, so no intervention is needed.
- **Lowest risk (`order_id=107391`, prob `0.0157`, base `0.0822`, sum SHAP `-4.2221`, raw margin `-4.1398`, diff `1.18e-06`):**
  Top contributions: `num__promo_used (-0.7019)`, `num__rider_load (-0.6115)`, `num__distance_km (-0.6097)`.
  *Operations view:* A short-distance promo order with an available rider shows negligible cancellation risk and can be dispatched automatically.

## Task 16 — Saved model artifacts

- `models/cancel_pipeline.joblib` (`0.0509 MB < 25 MB`, full pipeline starting with `build_features` via `FunctionTransformer`), verified by reload on 5 test rows.
- `models/cancel_threshold.json` (`threshold = 0.64`, `cost_fn_inr = 120`, `cost_fp_inr = 15`)