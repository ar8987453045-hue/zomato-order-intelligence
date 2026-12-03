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

  3. Linear and kNN"
     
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