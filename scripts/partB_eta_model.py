import os
import sys
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from src.features import build_features, make_preprocessor

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, cross_val_score

from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV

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

# ---- task 3: linear regression and kNN ----
y_train = train[TARGET].to_numpy()
y_test = test[TARGET].to_numpy()

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

# linear regression on the design matrix
lin = LinearRegression().fit(X, y_train)

# names of the columns after preprocessing
feature_names = design.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(lin.coef_, index=feature_names)
top3 = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)
print("Three largest linear coefficients:")
print(top3.round(3))

# kNN: choose k by 5-fold cross-validation on the TRAINING set only
cv = KFold(n_splits=5, shuffle=True, random_state=42)
k_rows = []
for k in range(3, 32, 2):
    scores = cross_val_score(KNeighborsRegressor(n_neighbors=k), X, y_train,
                             cv=cv, scoring="neg_root_mean_squared_error")
    k_rows.append({"k": k, "cv_rmse": round(float(-scores.mean()), 3)})
k_table = pd.DataFrame(k_rows)
print(k_table)
best_k = int(k_table.loc[k_table["cv_rmse"].idxmin(), "k"])
print("Best k:", best_k)

# ---- task 4: regularisation (alpha chosen by 5-fold CV on the training set) ----
alphas = np.logspace(-3, 2, 11)    # 0.001 ... 100, 11 values on a log grid

ridge = RidgeCV(alphas=alphas, cv=cv).fit(X, y_train)
lasso = LassoCV(alphas=alphas, cv=cv, max_iter=20000).fit(X, y_train)
enet = ElasticNetCV(alphas=alphas, l1_ratio=[0.2, 0.5, 0.8], cv=cv, max_iter=20000).fit(X, y_train)

print("Ridge alpha:", ridge.alpha_)
print("Lasso alpha:", lasso.alpha_)
print("ElasticNet alpha:", enet.alpha_, "| l1_ratio:", enet.l1_ratio_)

lasso_coefs = pd.Series(lasso.coef_, index=feature_names)
zeroed = lasso_coefs[lasso_coefs == 0].index.tolist()
print("Lasso zeroed coefficients:", len(zeroed))
print(zeroed)