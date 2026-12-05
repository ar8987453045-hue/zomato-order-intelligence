# Part B, Stage 1: Delivery-time (ETA) regression

## 1. Problem framing

- **Business brief:** show customers a delivery-time estimate they can trust.
- **Target:** `delivery_time_min` (minutes).
- **Problem type:** supervised regression.
- **Success metric:** RMSE in minutes (typical size of the error).
- **Baseline:** predict the training-set mean for every order.
- **Baseline test RMSE:** (paste your number) minutes.
- **Success criterion:** the final model must reduce test RMSE by at least 30 percent
  relative to the baseline, so the target RMSE is (paste your number) minutes.
- **Protocol:** the test set is used only for final reporting. All model selection,
  tuning and early stopping use training data only.

  ## 2. Feature engineering and leakage register

### Features built (in `src/features.py`, function `build_features`)

- `is_peak`: 1 if the order hour is 19 to 21 (dinner rush).
- `hour_sin`, `hour_cos`: hour encoded as a circle, so 23:00 and 00:00 are close.
- `freq_count`: number of training orders per restaurant, learned from the training set only (0 for an unseen restaurant).
- `dist_x_rain`: distance times a rain flag (interaction feature).
- `dist_band`: distance grouped into short, medium, long, very_long (binned feature).
- Restaurant details joined from `restaurants.csv`: cuisine, rating, avg_prep_min, price_tier.

### Preprocessing

All imputation values, scaling parameters, frequency counts and one-hot categories are learned from training data only. The linear models use `drop="first"`, and the printed matrix rank (33) equals the number of columns including the intercept (32 + 1), so the design matrix has full column rank. Tree models use the full one-hot encoding.

### Leakage register

| Column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Identifier, no predictive meaning |
| customer_id | Excluded | Identifier |
| cancelled | Excluded | Known only after the order ends |
| refund_issued | Excluded | Happens after delivery or cancellation |
| delivery_time_min | Excluded | This is the target |
| order_ts | Replaced | Turned into is_peak, hour_sin, hour_cos |
| restaurant_id | Replaced | Turned into freq_count and restaurant details |
| prep_time_min | Kept | Treated as the kitchen's prep estimate, available when the order is accepted |
| rider_load | Kept | Known when a rider is assigned, before the estimate is shown |

Part E (serving) must follow the same decisions for `prep_time_min` and `rider_load`.

## 3. Linear and kNN"
     
         k  cv_rmse
0    3    7.665
1    5    7.252
2    7    7.072
3    9    7.019
4   11    7.005
5   13    7.002
6   15    6.985
7   17    6.984
8   19    6.994
9   21    7.011
10  23    7.027
11  25    7.063
12  27    7.083
13  29    7.100
14  31    7.122
Best k: 17

### Three largest linear coefficients

| Feature | Coefficient | Meaning |
|---|---|---|
| cat__weather_heavy_rain | 13.919 | Heavy rain adds about 13.9 minutes compared with the baseline category clear. |
| num__distance_km | 11.165 | One standard deviation more distance adds about 11.2 minutes (feature is scaled). |
| cat__weather_rain | 5.858 | Rain adds about 5.9 minutes compared with the baseline category clear. |

A one-hot dummy's coefficient is a difference from the baseline category (clear, dropped by drop="first"), not an absolute value in minutes.

## 4. Regularisation

| Model | Chosen strength |
|---|---|
| Ridge | alpha = 1.0 |
| Lasso | alpha = 0.01 |
| ElasticNet | alpha = 0.0032, l1_ratio = 0.8 |
Lasso zeroed coefficients: 8
['num__items', 'num__price_tier', 'num__hour_sin', 'cat__city_Mumbai', 'cat__payment_mode_cod', 'cat__payment_mode_wallet', 'cat__cuisine_Pizza', 'cat__dist_band_very_long']

Lasso's penalty uses the absolute size of coefficients, which creates a sharp corner at zero so small coefficients can land exactly on zero; Ridge's squared penalty only shrinks them smoothly toward zero and never reaches it.Lasso set 8 coefficients exactly to zero.

## 5. Tree ensembles

One 80/20 split of the training set (random_state=42) is used for validation everywhere.

| Model | Validation RMSE (min) | Notes |
|---|---|---|
| Random forest (200 trees, min_samples_leaf=10) | 5.306 | OOB R2 0.8658, validation R2 0.8625 |
| XGBoost (lr 0.05, depth 5) | 4.988 | early stopping on the validation split, best iteration 140 |

The OOB and validation R-squared are close, so the forest is not overfitting.

## 5. Tree ensembles:

### Random Forest feature importance (Top 5)

| Rank | Impurity importance (training) | Permutation importance (validation RMSE increase, min) |
|---|---|---|
| 1 | `num__distance_km` (0.6793) | `num__distance_km` (10.1921) |
| 2 | `num__prep_time_min` (0.1502) | `num__prep_time_min` (3.2886) |
| 3 | `num__dist_x_rain` (0.0595) | `num__dist_x_rain` (1.6005) |
| 4 | `num__rider_load` (0.0245) | `num__is_peak` (0.7063) |
| 5 | `num__is_peak` (0.0234) | `num__rider_load` (0.6729) |

Impurity importance is computed on training splits and favors features with more distinct split values (such as `rider_load` over binary `is_peak`), whereas permutation importance measures the actual drop in validation accuracy when a feature is shuffled.

### Hyperparameter tuning (5-fold CV, training set only, no early stopping in CV)

| Model | Search method | Best parameters | Best CV RMSE (min) |
|---|---|---|---|
| Random Forest | `GridSearchCV` (12 configs) | `n_estimators=150`, `max_depth=15`, `min_samples_leaf=5` | 5.290 |
| XGBoost | `RandomizedSearchCV` (20 configs) | `n_estimators=150`, `max_depth=3`, `learning_rate=0.15`, `subsample=1.0`, `colsample_bytree=0.8`, `min_child_weight=5` | 4.936 |

## 6. Experiment log

All candidate models were compared using leak-free 5-fold cross-validation (`Pipeline` refitted per fold on `train.csv` only). Only the winning model was evaluated once on the locked test set (`2,392` rows), recorded in the final row of `experiments/eta_experiments.csv`.

| Step | Model | Split | RMSE (min) | Notes |
|---|---|---|---|---|
| 1_baseline | `DummyRegressor(mean)` | 5-fold CV | 14.555 | `train_mean=53.92` |
| 2_linear | `LinearRegression` | 5-fold CV | 4.782 | `drop=first, rank=33` |
| 3_knn | `KNeighborsRegressor(k=17)` | 5-fold CV | 6.983 | odd `k` in 3..31 |
| 4_ridge | `Ridge(alpha=1.0)` | 5-fold CV | 4.782 | L2 penalty |
| 4_lasso | `Lasso(alpha=0.01)` | 5-fold CV | 4.779 | zeroed=8 features |
| 4_elasticnet | `ElasticNet(alpha=0.0032, l1=0.8)` | 5-fold CV | 4.781 | L1+L2 mix |
| 5_rf_tuned | `RandomForestRegressor(tuned)` | 5-fold CV | 5.290 | `max_depth=15, min_samples_leaf=5, n_estimators=150` |
| 5_xgb_tuned | `XGBRegressor(tuned)` | 5-fold CV | 4.936 | `n_estimators=150, max_depth=3, lr=0.15, subsample=1.0, colsample=0.8, min_child=5` |
| **6_final_champion** | **`Lasso(alpha=0.01)`** | **locked test set (2392 rows)** | **4.910** | **66.71% below baseline (14.750 → 4.910)** |

Regularised linear models beat tree ensembles because delivery time increases smoothly and linearly with distance, prep time, and rider load, whereas tree splits approximate straight lines with step functions.

## 7. Residual and segment analysis

Evaluated on the locked test set (`2,392` rows) using the champion `Lasso(alpha=0.01)` pipeline:

- **Test RMSE:** `4.910` min | **Test MAE:** `3.537` min
- **Mean residual (bias):** `-0.041` min | **Std:** `4.909` min
- **Residual percentiles (5th / 50th / 95th):** `-7.41` / `-0.01` / `+7.09` min

### Error by city

| City | n | RMSE (min) | Mean bias (min) |
|---|---:|---:|---:|
| Bengaluru | 518 | 4.678 | 0.040 |
| Delhi | 450 | 4.667 | 0.137 |
| Hyderabad | 426 | 4.920 | -0.032 |
| Mumbai | 525 | 4.805 | 0.034 |
| Pune | 473 | 5.457 | -0.390 |

### Error by weather

| Weather | n | RMSE (min) | Mean bias (min) |
|---|---:|---:|---:|
| `clear` | 1670 | 4.890 | -0.048 |
| `rain` | 492 | 4.973 | -0.037 |
| `heavy_rain` | 184 | 4.653 | -0.450 |
| `NA` (missing) | 46 | 5.860 | +1.822 |

### Error by distance band

| Distance band | n | RMSE (min) | Mean bias (min) |
|---|---:|---:|---:|
| `short` | 540 | 3.516 | -0.127 |
| `medium` | 1075 | 3.954 | 0.020 |
| `long` | 467 | 4.537 | -0.202 |
| `very_long` | 219 | 5.783 | 0.440 |
| `unknown` (missing `distance_km`) | 91 | 13.764 | -0.574 |

### Error by peak hour (`is_peak`)

| Peak (19:00–21:59) | n | RMSE (min) | Mean bias (min) |
|---|---:|---:|---:|
| 0 (off-peak) | 1448 | 4.817 | -0.090 |
| 1 (peak) | 944 | 5.048 | 0.034 |

**Key findings:** Overall bias is virtually zero (`-0.041` min), and errors are consistent across cities and peak hours. Error rises naturally from `3.516` min on short trips to `5.783` min on very long trips, while the largest errors occur when `distance_km` (`13.764` min RMSE) or `weather` (`5.860` min RMSE, `+1.822` min bias) is missing and filled by simple imputation.

## 8. Saved model artifact

- **Saved pipeline:** `models/eta_model.joblib` (full scikit-learn `Pipeline` containing `build_features`, `make_preprocessor`, and `Lasso(alpha=0.01)`).
- **Saved metadata:** `models/eta_model_meta.json`.
- **Verification:** Reloaded `models/eta_model.joblib` and verified predictions on `test.head(5)` match the in-memory model exactly (`np.allclose` assertion passed).

# Part B, Stage 2: Cancellation Classification

## 1. Problem framing and class imbalance

- **Target:** `cancelled` (`1` = cancelled, `0` = delivered).
- **Class balance:** `9,568` training rows (`626` cancelled, `6.54%`) and `2,392` test rows (`157` cancelled, `6.56%`).
- **Why accuracy is misleading:** Predicting `0` for every order achieves `93.46%` accuracy while catching `0%` of cancellations. We evaluate using **ROC-AUC**, **PR-AUC** (average precision), **Precision / Recall / F1** on class `1`, and **Brier score** for probability calibration.
- **Leakage prevention:** Features come from `src/features.py` (`build_features`), which excludes `cancelled`, `refund_issued` (post-outcome leak), and `delivery_time_min` (only known after delivery). All imputation, scaling, one-hot encoding, and SMOTE resampling run inside CV pipelines on training data only.

## 2. Model comparison (5-fold Stratified CV, training set only)

| Step | Model | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1_baseline_cv | `Dummy (most_frequent)` | 0.50 | 0.5000 | 0.0654 | 0.0000 | 0.0000 | 0.0000 |
| 1_baseline_cv | `LogReg (unweighted)` | 0.50 | 0.7790 | 0.2611 | 0.5029 | 0.0527 | 0.0946 |
| 1_baseline_cv | `LogReg (balanced)` | 0.50 | 0.7766 | 0.2522 | 0.1529 | 0.6822 | 0.2497 |
| 2_imbalance_cv | `LogReg + SMOTE` | 0.50 | 0.7740 | 0.2530 | 0.1538 | 0.6886 | 0.2514 |
| 2_imbalance_cv | `RF (balanced)` | 0.50 | 0.7694 | 0.2434 | 0.2520 | 0.3978 | 0.3078 |
| 2_imbalance_cv | `RF + SMOTE` | 0.50 | 0.7648 | 0.2323 | 0.3634 | 0.1006 | 0.1568 |
| 2_imbalance_cv | `XGB (unweighted)` | 0.50 | 0.7835 | 0.2732 | 0.6109 | 0.0575 | 0.1043 |
| 2_imbalance_cv | `XGB (scale_pos_weight)` | 0.50 | 0.7794 | 0.2639 | 0.1664 | 0.6246 | 0.2627 |
| 3_xgb_tuned_cv | `XGBClassifier (tuned)` | 0.20 | 0.7896 | 0.2819 | 0.3158 | 0.3259 | 0.3208 |

- **Top logistic regression drivers (log-odds):** `payment_mode_cod` (`+1.239`), `weather_heavy_rain` (`+1.109`), `items` (`+0.796`), `order_value_inr` (`-0.657`), `rider_load` (`+0.578`).
- **Imbalance strategy:** `SMOTE` inside CV gave no gain over `class_weight="balanced"` on Logistic Regression and hurt Random Forest (`0.2323` vs `0.2434` PR-AUC). Keeping real unweighted probabilities with `XGBClassifier` and tuning the decision threshold achieved both the best ranking (`0.2819` PR-AUC) and well-calibrated probabilities.

