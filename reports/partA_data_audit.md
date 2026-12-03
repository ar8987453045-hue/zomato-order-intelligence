# Part A: Data foundation and statistical audit

## Cleaning log

| step | rows | missing |
|---|---|---|
| raw | 12400 | 1245 |
| 1 remove duplicates | 12000 | 1200 |
| 2 standardise strings | 12000 | 1440 |
| 3 correct types | 12000 | 1440 |
| 4 remove impossible rows | 11960 | 1437 |

## Split and imputation

All statistics (outlier fences, medians, mode) are learned from the training set only and applied to both sets. The test set is never used to compute any statistic.

- Train rows: 9568
- Test rows: 2392
- Outliers flagged: train 124, test 30

## Merged training data: summary tables

### Mean delivery time, orders and cancellation rate by city and weather

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1332 | 0.059 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.164 |
| Bengaluru | rain | 57.988 | 420 | 0.052 |
| Delhi | clear | 51.388 | 1304 | 0.052 |
| Delhi | heavy_rain | 64.714 | 149 | 0.134 |
| Delhi | rain | 57.213 | 409 | 0.046 |
| Hyderabad | clear | 51.418 | 1249 | 0.057 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.118 |
| Hyderabad | rain | 56.65 | 365 | 0.063 |
| Mumbai | clear | 51.495 | 1502 | 0.073 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.134 |
| Mumbai | rain | 58.15 | 431 | 0.074 |
| Pune | clear | 51.621 | 1372 | 0.051 |
| Pune | heavy_rain | 67.694 | 162 | 0.16 |
| Pune | rain | 57.215 | 428 | 0.056 |

### Percentage of orders with delivery time above 60 minutes, by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.285 |
| Delhi | 30.72 |
| Hyderabad | 29.198 |
| Mumbai | 30.109 |
| Pune | 30.02 |

NumPy check: maximum difference from pandas was 0.00e+00 (percentages) and 1.07e-13 (matrix).

## Exploratory analysis (training set only)

### Skewness before and after a log transform

| variable | skew_before_log | skew_after_log |
|---|---|---|
| delivery_time_min | 0.717 | -0.073 |
| order_value_inr | 10.576 | 0.674 |

### Three features most correlated with delivery_time_min

| feature | correlation |
|---|---|
| distance_km | 0.782 |
| prep_time_min | 0.37 |
| rider_load | 0.191 |

### Data-quality table

| dimension | defect_found | rows_affected | fixed_by |
|---|---|---|---|
| accuracy | impossible values: items=0 (25 rows), distance_km<0 (15 rows) | 40 | cleaning step 4 (remove impossible rows) |
| completeness | missing numeric values (1200 cells) and text 'NA' in weather (240 rows) | 240 | step 2 (text NA to missing) and train-only median/mode imputation |
| consistency | dd/mm/YYYY dates (2400 rows), dirty city text (1438 rows), values stored as text (1200 rows), duplicate rows (400) | 5438 | steps 1, 2 and 3 (duplicates, city text, types and dates) |
| timeliness | timestamps outside 1 Jan to 30 Apr 2026 or in the future | 0 | none needed: none found (0 rows is a valid result) |

## Hypothesis tests (imputed training set, alpha = 0.05)

### Test 8.i normality check

Shapiro-Wilk p-values on 500-row samples: clear = 2.175e-09, rain = 9.232e-06. At least one group is not normal, so the rank-based Mann-Whitney U test is used.

### Results

| test | H0 | H1 | statistic | p_value | alpha | decision |
|---|---|---|---|---|---|---|
| 8.i Mann-Whitney U test: clear vs rain | mean delivery time is the same in clear and rain | mean delivery time differs between clear and rain | 89128.5 | 4e-15 | 0.05 | Rain changes delivery time; show longer ETAs when it rains. |
| 8.ii Kruskal-Wallis test: five cities | mean delivery time is equal in all five cities | at least one city has a different mean delivery time | 2.994 | 0.559 | 0.05 | No city difference found; one ETA model for all cities is fine. |
| 8.iii Chi-square test of independence: payment_mode vs cancelled | payment mode and cancellation are independent | payment mode and cancellation are associated | 182.225 | 2.92e-39 | 0.05 | Cancellation rates differ by payment mode; flag high-risk modes for review. |

### Test 8.iii observed counts

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

### Test 8.iii expected counts

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

A significant association does not prove that payment mode causes cancellation; other factors such as order value or distance could drive both.

### Test 8.iv 95 percent confidence interval

n = 9568, mean = 53.92, s = 14.56, 95% CI = (53.62, 54.21) minutes.

Interpretation: if we repeated the sampling many times, about 95 percent of intervals built this way would contain the true mean delivery time. It does not mean 95 percent of orders fall inside the interval.

- Type I error (test 1, clear vs rain): concluding that rain changes delivery time when it really does not (a false alarm).
- Type II error (test 1, clear vs rain): failing to detect a real effect of rain on delivery time (a missed effect).
