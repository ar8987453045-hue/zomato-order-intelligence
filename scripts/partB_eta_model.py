import os
import numpy as np
import pandas as pd

os.makedirs("reports", exist_ok=True)

# ---- load the Part A split (the files with missing values, NOT the imputed ones;
#      the pipeline will impute inside cross-validation later) ----
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

TARGET = "delivery_time_min"

# ---- task 1: baseline = predict the training mean for every order ----
train_mean = train[TARGET].mean()
baseline_pred = np.full(len(test), train_mean)
baseline_rmse = float(np.sqrt(np.mean((test[TARGET] - baseline_pred) ** 2)))
target_rmse = baseline_rmse * 0.70     # 30 percent reduction

print(f"Training mean delivery time: {train_mean:.2f} min")
print(f"Baseline test RMSE: {baseline_rmse:.3f} min")
print(f"Target (30% lower): {target_rmse:.3f} min")