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