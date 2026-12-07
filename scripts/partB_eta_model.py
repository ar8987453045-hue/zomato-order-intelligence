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

import hashlib
from sklearn.metrics import mean_absolute_error, r2_score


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

# ---- task 6: rubric-compliant experiment_log.csv (>=12 runs, SHA-256 data_version) ----
os.makedirs("experiments", exist_ok=True)
os.makedirs("models", exist_ok=True)

with open("data/train.csv", "rb") as f:
    train_sha256 = hashlib.sha256(f.read()).hexdigest()

def make_full_pipe(model, drop_first):
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(drop_first=drop_first)),
        ("model", model),
    ])

def log_run(run_id, model_name, estimator, drop_first, params_dict, notes=""):
    pipe_cv = make_full_pipe(estimator, drop_first=drop_first)
    scores = cross_val_score(
        pipe_cv, train, y_train, cv=cv,
        scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    cv_rmses = -scores

    pipe_val = make_full_pipe(estimator, drop_first=drop_first)
    pipe_val.fit(train_sub, y_sub)
    val_pred = pipe_val.predict(val_sub)
    v_rmse = round(rmse(y_val, val_pred), 3)

    return {
        "run_id": run_id,
        "model": model_name,
        "data_version": train_sha256,
        "params_json": json.dumps(params_dict, sort_keys=True),
        "cv_rmse_mean": round(float(cv_rmses.mean()), 3),
        "cv_rmse_std": round(float(cv_rmses.std()), 3),
        "val_rmse": v_rmse,
        "test_rmse": np.nan,
        "test_mae": np.nan,
        "test_r2": np.nan,
        "notes": notes,
    }, pipe_cv

run_specs = [
    ("RUN-01", "LinearRegression", LinearRegression(), True, {"drop": "first"}, "OLS baseline"),
    ("RUN-02", f"KNeighborsRegressor(k={best_k})", KNeighborsRegressor(n_neighbors=best_k), True,
     {"n_neighbors": best_k}, "Best odd k from 5-fold CV"),
    ("RUN-03", "Ridge", Ridge(alpha=float(ridge.alpha_)), True, {"alpha": float(ridge.alpha_)}, "L2 regularisation"),
    ("RUN-04", "Lasso", Lasso(alpha=float(lasso.alpha_), max_iter=20000), True,
     {"alpha": float(lasso.alpha_)}, f"L1 regularisation; zeroed={len(zeroed)}"),
    ("RUN-05", "ElasticNet", ElasticNet(alpha=float(enet.alpha_), l1_ratio=float(enet.l1_ratio_), max_iter=20000), True,
     {"alpha": round(float(enet.alpha_), 5), "l1_ratio": float(enet.l1_ratio_)}, "L1+L2 mix"),
    ("RUN-06", "RandomForestRegressor(base)",
     RandomForestRegressor(n_estimators=200, min_samples_leaf=10, random_state=42, n_jobs=-1), False,
     {"n_estimators": 200, "min_samples_leaf": 10}, "Untuned RF"),
]

# Add top 3 RF GridSearch configs (RUN-07..RUN-09)
rf_order = np.argsort(rf_search.cv_results_["rank_test_score"])[:3]
for idx_i, r_idx in enumerate(rf_order, start=7):
    p = {k.replace("model__", ""): v for k, v in rf_search.cv_results_["params"][r_idx].items()}
    run_specs.append((
        f"RUN-{idx_i:02d}", f"RandomForestRegressor(grid_{idx_i-6})",
        RandomForestRegressor(**p, random_state=42, n_jobs=-1), False, p, "RF GridSearchCV candidate"
    ))

# RUN-10: XGBoost with early-stopped n_estimators (no early_stopping_rounds inside CV)
xgb_n_opt = int(xgb.best_iteration + 1)
run_specs.append((
    "RUN-10", "XGBRegressor(early_stop_n)",
    XGBRegressor(n_estimators=xgb_n_opt, learning_rate=0.05, max_depth=5, random_state=42, n_jobs=-1), False,
    {"n_estimators": xgb_n_opt, "learning_rate": 0.05, "max_depth": 5}, "Fixed trees from val early stop"
))

# Add top 3 XGB RandomizedSearch configs (RUN-11..RUN-13)
xgb_order = np.argsort(xgb_search.cv_results_["rank_test_score"])[:3]
for idx_i, x_idx in enumerate(xgb_order, start=11):
    p = {k.replace("model__", ""): v for k, v in xgb_search.cv_results_["params"][x_idx].items()}
    run_specs.append((
        f"RUN-{idx_i:02d}", f"XGBRegressor(rand_{idx_i-10})",
        XGBRegressor(**p, random_state=42, n_jobs=-1), False, p, "XGB RandomizedSearchCV candidate"
    ))

exp_rows = []
cv_candidates = []
for r_id, m_name, est, df_flag, p_dict, note in run_specs:
    row, pipe_obj = log_run(r_id, m_name, est, df_flag, p_dict, note)
    exp_rows.append(row)
    cv_candidates.append((row["cv_rmse_mean"], row["val_rmse"], m_name, p_dict, pipe_obj))

# Select champion strictly by lowest 5-fold CV RMSE (never touching test)
best_cv_mean, best_val_rmse, champ_name, champ_params, champ_pipe = min(cv_candidates, key=lambda x: x[0])
champ_pipe.fit(train, y_train)
y_test_pred = champ_pipe.predict(test)

final_test_rmse = round(rmse(y_test, y_test_pred), 3)
final_test_mae = round(float(mean_absolute_error(y_test, y_test_pred)), 3)
final_test_r2 = round(float(r2_score(y_test, y_test_pred)), 4)
reduction_pct = round(100.0 * (baseline_rmse - final_test_rmse) / baseline_rmse, 2)

# Recompute CV std for champion row
champ_row = [r for r in exp_rows if r["model"] == champ_name][0]
exp_rows.append({
    "run_id": "FINAL",
    "model": champ_name,
    "data_version": train_sha256,
    "params_json": json.dumps(champ_params, sort_keys=True),
    "cv_rmse_mean": best_cv_mean,
    "cv_rmse_std": champ_row["cv_rmse_std"],
    "val_rmse": best_val_rmse,
    "test_rmse": final_test_rmse,
    "test_mae": final_test_mae,
    "test_r2": final_test_r2,
    "notes": f"{reduction_pct}% below baseline ({baseline_rmse:.3f} -> {final_test_rmse:.3f})",
})

exp_df = pd.DataFrame(exp_rows)
exp_df.to_csv("experiments/experiment_log.csv", index=False)
print(f"\nSaved {len(exp_df)} runs to experiments/experiment_log.csv (data_version={train_sha256[:12]}...):")
print(exp_df[["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2"]].to_string(index=False))

# ---- task 7: residual & segment analysis (3 distance bands + distance missing) ----
residuals = y_test - y_test_pred
dist_raw = test["distance_km"]
band_3 = pd.Series("distance missing", index=test.index, dtype="object")
has_dist = dist_raw.notna()
band_3[has_dist] = pd.cut(
    dist_raw[has_dist],
    bins=[-np.inf, 2.0, 5.0, np.inf],
    labels=["short (<=2 km)", "medium (2-5 km)", "long (>5 km)"],
).astype(str)

eval_df = pd.DataFrame({
    "city": test["city"].values,
    "dist_group": band_3.values,
    "actual": y_test,
    "pred": y_test_pred,
    "residual": residuals,
})

print("\nOverall test residuals (actual - predicted):")
print(f"Mean residual: {residuals.mean():+.3f} min | Residual std: {residuals.std():.3f} min")
print(f"Test RMSE: {final_test_rmse:.3f} min | Test MAE: {final_test_mae:.3f} min | Test R2: {final_test_r2:.4f}")

city_tbl = eval_df.groupby("city").agg(
    n=("actual", "size"),
    rmse_min=("residual", lambda r: round(float(np.sqrt(np.mean(r ** 2))), 3)),
    resid_std=("residual", lambda r: round(float(r.std()), 3)),
).reset_index()
print("\nTest RMSE by city:")
print(city_tbl.to_string(index=False))

dist_tbl = eval_df.groupby("dist_group").agg(
    n=("actual", "size"),
    rmse_min=("residual", lambda r: round(float(np.sqrt(np.mean(r ** 2))), 3)),
    resid_std=("residual", lambda r: round(float(r.std()), 3)),
).reset_index()
print("\nTest RMSE by distance band (with separate 'distance missing' row):")
print(dist_tbl.to_string(index=False))

# ---- task 8: save models/eta_pipeline.joblib (<25 MB), SHA-256, and verify 5 test rows ----
pipe_path = "models/eta_pipeline.joblib"
joblib.dump(champ_pipe, pipe_path, compress=3)
size_mb = os.path.getsize(pipe_path) / (1024 * 1024)
with open(pipe_path, "rb") as f:
    model_sha256 = hashlib.sha256(f.read()).hexdigest()

reloaded = joblib.load(pipe_path)
five_preds = reloaded.predict(test.head(5))
assert np.allclose(five_preds, y_test_pred[:5]), "Reloaded pipeline prediction mismatch!"
assert size_mb < 25.0, f"Model file too large: {size_mb:.2f} MB"

# Also update metadata JSON for Part E compatibility
with open("models/eta_model_meta.json", "w") as f:
    json.dump({
        "champion_model": champ_name,
        "pipeline_path": pipe_path,
        "pipeline_sha256": model_sha256,
        "size_mb": round(size_mb, 4),
        "data_version_sha256": train_sha256,
        "baseline_test_rmse_min": round(float(baseline_rmse), 3),
        "final_test_rmse_min": final_test_rmse,
        "test_mae_min": final_test_mae,
        "test_r2": final_test_r2,
        "reduction_pct": reduction_pct,
    }, f, indent=2)

print(f"\nSaved {pipe_path} ({size_mb:.4f} MB)")
print(f"Pipeline SHA-256: {model_sha256}")
print(f"Data SHA-256:     {train_sha256}")
print("5 test row predictions:", np.round(five_preds, 2))