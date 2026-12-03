import os
import sys
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from src.features import build_features, make_preprocessor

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

# ---- task 2: leak-free feature pipeline ----
freq_counts = train["restaurant_id"].value_counts().to_dict()   # TRAINING data only

features_step = FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
prep = make_preprocessor(drop_first=True)
design = Pipeline([("features", features_step), ("prep", prep)])

X = design.fit_transform(train)          # fit on training data only
X_test = design.transform(test)          # reuse the same learned values

rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
print("Design matrix shape:", X.shape)
print("Columns + intercept:", X.shape[1] + 1, "| matrix rank:", rank)
assert rank == X.shape[1] + 1, "design matrix is rank-deficient"
print("Test matrix shape:", X_test.shape)