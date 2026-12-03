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

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet

import json
import joblib
from sklearn.metrics import mean_absolute_error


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

# ---- task 5: tree models on the full one-hot design ----
design_tree = Pipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("prep", make_preprocessor(drop_first=False)),
])

# one 80/20 validation split of the TRAINING set, reused everywhere
tr_idx, val_idx = train_test_split(np.arange(len(train)), test_size=0.2, random_state=42)
train_sub = train.iloc[tr_idx]
val_sub = train.iloc[val_idx]
y_sub = train_sub[TARGET].to_numpy()
y_val = val_sub[TARGET].to_numpy()

X_sub = design_tree.fit_transform(train_sub)   # fitted on the 80 percent only
X_val = design_tree.transform(val_sub)

# random forest with out-of-bag scoring
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True,
                           n_jobs=-1, random_state=42).fit(X_sub, y_sub)
print("RF OOB R2:", round(rf.oob_score_, 4))
print("RF validation R2:", round(r2_score(y_val, rf.predict(X_val)), 4))
print("RF validation RMSE:", round(rmse(y_val, rf.predict(X_val)), 3))

# XGBoost with early stopping on the validation split
xgb = XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=5,
                   early_stopping_rounds=30, random_state=42, n_jobs=-1)
xgb.fit(X_sub, y_sub, eval_set=[(X_val, y_val)], verbose=False)
print("XGB best iteration:", xgb.best_iteration)
print("XGB validation RMSE:", round(rmse(y_val, xgb.predict(X_val)), 3))

# ---- task 5 (part 2): feature importances (random forest) ----
tree_names = design_tree.named_steps["prep"].get_feature_names_out()

imp_impurity = pd.Series(rf.feature_importances_, index=tree_names)
top5_impurity = imp_impurity.sort_values(ascending=False).head(5)
print("\nTop 5 features (RF impurity importance):")
print(top5_impurity.round(4))

perm = permutation_importance(
    rf, X_val, y_val,
    n_repeats=10,
    random_state=42,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
imp_perm = pd.Series(perm.importances_mean, index=tree_names)
top5_perm = imp_perm.sort_values(ascending=False).head(5)
print("\nTop 5 features (RF permutation importance on validation set):")
print(top5_perm.round(4))

# ---- task 5 (part 2): hyperparameter tuning (no early stopping inside CV) ----
# 1) Exhaustive grid search on Random Forest (2 x 3 x 2 = 12 configs)
rf_pipe = Pipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("prep", make_preprocessor(drop_first=False)),
    ("model", RandomForestRegressor(random_state=42, n_jobs=1)),
])
rf_grid_params = {
    "model__n_estimators": [150, 300],
    "model__max_depth": [10, 15, None],
    "model__min_samples_leaf": [5, 10],
}
rf_search = GridSearchCV(
    rf_pipe,
    param_grid=rf_grid_params,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
rf_search.fit(train, y_train)
print("\nBest RF params (GridSearchCV):", rf_search.best_params_)
print("Best RF CV RMSE:", round(float(-rf_search.best_score_), 3))

# 2) Randomised search on XGBoost (20 configs, no early_stopping_rounds in CV)
xgb_pipe = Pipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("prep", make_preprocessor(drop_first=False)),
    ("model", XGBRegressor(random_state=42, n_jobs=1)),
])
xgb_dist = {
    "model__n_estimators": [100, 150, 200, 300],
    "model__max_depth": [3, 4, 5, 6, 7],
    "model__learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "model__min_child_weight": [1, 3, 5, 10],
}
xgb_search = RandomizedSearchCV(
    xgb_pipe,
    param_distributions=xgb_dist,
    n_iter=20,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=-1,
)
xgb_search.fit(train, y_train)
print("\nBest XGB params (RandomizedSearchCV):", xgb_search.best_params_)
print("Best XGB CV RMSE:", round(float(-xgb_search.best_score_), 3))

# ---- task 6: leak-free experiment log + true champion selection ----
os.makedirs("experiments", exist_ok=True)

def linear_pipe(model):
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(drop_first=True)),
        ("model", model),
    ])

def cv_rmse(estimator, X_in, y_in):
    scores = cross_val_score(estimator, X_in, y_in, cv=cv,
                             scoring="neg_root_mean_squared_error", n_jobs=-1)
    return round(float(-scores.mean()), 3)

candidates = [
    ("1_baseline", "DummyRegressor(mean)", linear_pipe(DummyRegressor(strategy="mean")),
     f"train_mean={train_mean:.2f}"),
    ("2_linear", "LinearRegression", linear_pipe(LinearRegression()),
     "drop=first, rank=33"),
    ("3_knn", f"KNeighborsRegressor(k={best_k})", linear_pipe(KNeighborsRegressor(n_neighbors=best_k)),
     "odd k in 3..31"),
    ("4_ridge", f"Ridge(alpha={ridge.alpha_})", linear_pipe(Ridge(alpha=ridge.alpha_)),
     "L2 penalty"),
    ("4_lasso", f"Lasso(alpha={lasso.alpha_})", linear_pipe(Lasso(alpha=lasso.alpha_, max_iter=20000)),
     f"zeroed={len(zeroed)} features"),
    ("4_elasticnet", f"ElasticNet(alpha={round(float(enet.alpha_), 4)}, l1={enet.l1_ratio_})",
     linear_pipe(ElasticNet(alpha=enet.alpha_, l1_ratio=enet.l1_ratio_, max_iter=20000)),
     "L1+L2 mix"),
]

exp_rows = []
cv_pool = []   # (cv_score, model_name, fitted_or_unfitted_pipe)

for step, name, pipe, notes in candidates:
    score = cv_rmse(pipe, train, y_train)
    exp_rows.append({"step": step, "model": name, "split": "5-fold CV",
                     "rmse_min": score, "notes": notes})
    cv_pool.append((score, name, pipe))

rf_cv = round(float(-rf_search.best_score_), 3)
xgb_cv = round(float(-xgb_search.best_score_), 3)
exp_rows.append({"step": "5_rf_tuned", "model": "RandomForestRegressor(tuned)", "split": "5-fold CV",
                 "rmse_min": rf_cv, "notes": str(rf_search.best_params_)})
exp_rows.append({"step": "5_xgb_tuned", "model": "XGBRegressor(tuned)", "split": "5-fold CV",
                 "rmse_min": xgb_cv, "notes": str(xgb_search.best_params_)})
cv_pool.append((rf_cv, "RandomForestRegressor(tuned)", rf_search.best_estimator_))
cv_pool.append((xgb_cv, "XGBRegressor(tuned)", xgb_search.best_estimator_))

# Pick the overall lowest 5-fold CV RMSE across all 8 models
best_cv_score, champ_name, champ_pipe = min(cv_pool, key=lambda x: x[0])
champ_pipe.fit(train, y_train)

y_test_pred = champ_pipe.predict(test)
final_test_rmse = round(rmse(y_test, y_test_pred), 3)
reduction_pct = round(100.0 * (baseline_rmse - final_test_rmse) / baseline_rmse, 2)

exp_rows.append({
    "step": "6_final_champion",
    "model": champ_name,
    "split": "locked test set (2392 rows)",
    "rmse_min": final_test_rmse,
    "notes": f"{reduction_pct}% below baseline ({baseline_rmse:.3f} -> {final_test_rmse:.3f})",
})

exp_df = pd.DataFrame(exp_rows)
exp_df.to_csv("experiments/eta_experiments.csv", index=False)
print("\nExperiment log saved to experiments/eta_experiments.csv:")
print(exp_df.to_string(index=False))

# ---- task 7: residual and segment analysis (champion model on test set) ----
residuals = y_test - y_test_pred   # positive = actual took longer than predicted
test_feats = build_features(test, freq_counts)

eval_df = pd.DataFrame({
    "city": test_feats["city"].values,
    "weather": test["weather"].fillna("NA").values,
    "dist_band": test_feats["dist_band"].values,
    "is_peak": test_feats["is_peak"].values,
    "actual": y_test,
    "pred": y_test_pred,
    "residual": residuals,
})

print("\nOverall test residuals:")
print(f"Test RMSE: {final_test_rmse:.3f} min | MAE: {mean_absolute_error(y_test, y_test_pred):.3f} min")
print(f"Mean residual (bias): {residuals.mean():+.3f} min | Std: {residuals.std():.3f} min")
print(
    "5th / 50th / 95th residual percentiles: "
    f"{np.percentile(residuals, 5):+.2f} / {np.percentile(residuals, 50):+.2f} / {np.percentile(residuals, 95):+.2f} min"
)

for seg_col in ["city", "weather", "dist_band", "is_peak"]:
    seg_table = (
        eval_df.groupby(seg_col, observed=False)
        .agg(
            n=("actual", "size"),
            rmse_min=("residual", lambda r: round(float(np.sqrt(np.mean(r ** 2))), 3)),
            mean_bias=("residual", lambda r: round(float(r.mean()), 3)),
        )
        .reset_index()
    )
    print(f"\nSegment error by {seg_col}:")
    print(seg_table.to_string(index=False))

# ---- task 8: save the champion pipeline ----
os.makedirs("models", exist_ok=True)
model_path = "models/eta_model.joblib"
joblib.dump(champ_pipe, model_path)

loaded_pipe = joblib.load(model_path)
check_pred = loaded_pipe.predict(test.head(5))
assert np.allclose(check_pred, y_test_pred[:5]), "Saved model prediction mismatch!"

meta = {
    "champion_model": champ_name,
    "baseline_test_rmse_min": round(float(baseline_rmse), 3),
    "final_test_rmse_min": final_test_rmse,
    "reduction_pct": reduction_pct,
    "test_mae_min": round(float(mean_absolute_error(y_test, y_test_pred)), 3),
    "n_train": len(train),
    "n_test": len(test),
}
with open("models/eta_model_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print(f"\nSaved champion pipeline to {model_path} (reload check passed).")