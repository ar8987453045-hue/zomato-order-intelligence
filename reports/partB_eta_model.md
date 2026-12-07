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

## 6. Experiment log and validation protocol

All runs are logged in `experiments/experiment_log.csv` (`14` rows: `RUN-01` through `RUN-13` plus `FINAL`) with `data_version = 923006c6e94cf2a74a13eb5171e66519df512b19410e968bdf9435953d59d893` (SHA-256 of `data/train.csv`). Frequency counts (`freq_counts`) use no target, so computing them once on `train.csv` is leak-free. All candidate models were selected purely using 5-fold CV and the 80/20 validation split (`random_state=42`); `test_*` columns remain empty except on the single `FINAL` row.

| `run_id` | Model | CV RMSE mean | CV RMSE std | Val RMSE | Test RMSE | Test MAE | Test R2 |
|---|---|---:|---:|---:|---:|---:|---:|
| RUN-01 | `LinearRegression` | 4.782 | 0.141 | 4.769 | — | — | — |
| RUN-02 | `KNeighborsRegressor(k=17)` | 6.983 | 0.230 | 6.902 | — | — | — |
| RUN-03 | `Ridge` | 4.782 | 0.141 | 4.768 | — | — | — |
| RUN-04 | `Lasso` | 4.779 | 0.142 | 4.766 | — | — | — |
| RUN-05 | `ElasticNet` | 4.781 | 0.141 | 4.766 | — | — | — |
| RUN-06 | `RandomForestRegressor(base)` | 5.358 | 0.129 | 5.306 | — | — | — |
| RUN-07 | `RandomForestRegressor(grid_1)` | 5.290 | 0.131 | 5.253 | — | — | — |
| RUN-08 | `RandomForestRegressor(grid_2)` | 5.291 | 0.131 | 5.253 | — | — | — |
| RUN-09 | `RandomForestRegressor(grid_3)` | 5.291 | 0.137 | 5.248 | — | — | — |
| RUN-10 | `XGBRegressor(early_stop_n)` | 4.986 | 0.129 | 4.988 | — | — | — |
| RUN-11 | `XGBRegressor(rand_1)` | 4.936 | 0.142 | 4.949 | — | — | — |
| RUN-12 | `XGBRegressor(rand_2)` | 4.940 | 0.150 | 4.957 | — | — | — |
| RUN-13 | `XGBRegressor(rand_3)` | 4.963 | 0.141 | 4.982 | — | — | — |
| **FINAL** | **`Lasso(alpha=0.01)`** | **4.779** | **0.142** | **4.766** | **4.910** | **3.537** | **0.8892** |

- **Success check:** Baseline test RMSE is `14.750` min (30% reduction target: `10.325` min). From the `FINAL` row, our champion achieves **`4.910` min** (**`66.71%` reduction**), beating the target easily.

## 7. Residual and segment analysis

- **Overall test residuals (`actual - predicted`):** Mean residual = `-0.041` min, residual std = `4.909` min, Test RMSE = `4.910` min, Test MAE = `3.537` min, Test R2 = `0.8892`.
- **Business translation:** A typical delivery-time estimate is off by about **3.5 minutes** (MAE `3.537` min, RMSE `4.910` min).

### Test RMSE and residual spread by city

| City | n | RMSE (min) | Residual std (min) |
|---|---:|---:|---:|
| Bengaluru | 518 | 4.678 | 4.682 |
| Delhi | 450 | 4.667 | 4.670 |
| Hyderabad | 426 | 4.920 | 4.926 |
| Mumbai | 525 | 4.805 | 4.810 |
| Pune | 473 | 5.457 | 5.449 |

### Test RMSE and residual spread by distance band (cut points: 2 km, 5 km)

| Distance group | n | RMSE (min) | Residual std (min) |
|---|---:|---:|---:|
| `short (<=2 km)` | 540 | 3.516 | 3.517 |
| `medium (2-5 km)` | 1075 | 3.954 | 3.956 |
| `long (>5 km)` | 686 | 4.969 | 4.973 |
| `distance missing` | 91 | 13.764 | 13.828 |

- **Spread pattern:** The spread of errors **widens steadily with distance** (`3.517` → `3.956` → `4.973` min), meaning longer trips carry higher delivery-time uncertainty and should be shown to customers as a wider ETA range (e.g., ±5–10 minutes) rather than a single exact minute.
- **Model limitations:** The model is least reliable when `distance_km` is missing (`91` orders, `13.764` min RMSE) because median imputation guesses a mid-range trip regardless of true distance. It also assumes `prep_time_min` and `rider_load` are available at estimate time and cannot account for unlogged events such as traffic accidents or sudden kitchen delays.

## 8. Saved model artifact

- **Artifact path:** `models/eta_pipeline.joblib` (`0.0035 MB`, well under the 25 MB limit, saved with `compress=3` using `build_features` as its first step).
- **SHA-256 hash:** `77969c575005edf5f9219266d928c45c5e895c88bf1ff60e53bf0c248b2f845d`.
- **Verification:** Reloaded `models/eta_pipeline.joblib` and predicted 5 rows of `data/test.csv` (`[49.49, 56.91, 58.78, 35.21, 58.42]`), matching in-memory predictions identically.
- **Security note:** A `.joblib` (pickle-based) model file can execute arbitrary code on deserialization and must **never be loaded from an untrusted source**.