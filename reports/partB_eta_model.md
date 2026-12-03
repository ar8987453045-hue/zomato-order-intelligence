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