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
