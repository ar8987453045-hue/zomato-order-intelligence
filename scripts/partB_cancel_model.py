import json
import os
import sys
sys.path.insert(0, ".")

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import CAT_COLS, NUM_COLS, build_features, make_preprocessor

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
TARGET = "cancelled"
y_train = train[TARGET].to_numpy()
y_test = test[TARGET].to_numpy()
freq_counts = train["restaurant_id"].value_counts().to_dict()

# ---- Task 9: Framing and imbalance diagnostics ----
print("=== TASK 9: Imbalance Diagnostics ===")
print(f"Train: {len(y_train)} rows | pos={y_train.sum()} ({y_train.mean():.4%}) | neg={(y_train == 0).sum()}")
print(f"Test:  {len(y_test)} rows  | pos={y_test.sum()} ({y_test.mean():.4%}) | neg={(y_test == 0).sum()}")

dummy = DummyClassifier(strategy="constant", constant=0).fit(train, y_train)
dummy_acc = accuracy_score(y_test, dummy.predict(test))
noskill_pr = float(y_test.mean())
print(f"Dummy ('never cancelled') test accuracy: {dummy_acc:.4f} | No-skill PR-AUC: {noskill_pr:.4f}")

# ---- Task 10: Leakage audit with evidence ----
print("\n=== TASK 10: Leakage Audit With Evidence ===")
def build_leaky_features(df, freq_counts):
    feats = build_features(df, freq_counts).copy()
    feats["refund_issued"] = df["refund_issued"].to_numpy()
    feats["delivery_time_min"] = df["delivery_time_min"].to_numpy()
    return feats

leaky_num = NUM_COLS + ["refund_issued", "delivery_time_min"]
leaky_prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), leaky_num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), CAT_COLS),
])
leaky_pipe = Pipeline([
    ("features", FunctionTransformer(build_leaky_features, kw_args={"freq_counts": freq_counts})),
    ("prep", leaky_prep),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])
leaky_pipe.fit(train, y_train)
leaky_auc = roc_auc_score(y_test, leaky_pipe.predict_proba(test)[:, 1])
print(f"Leaky LogisticRegression (with refund_issued + delivery_time_min) test ROC-AUC: {leaky_auc:.4f}")

# Helper for leak-free pipelines
def make_pipe(model, drop_first=True):
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(drop_first=drop_first)),
        ("model", model),
    ])

# ---- Task 11: Logistic regression & hand-verified confusion matrix metrics ----
print("\n=== TASK 11: Logistic Regression & Hand-Verified Metrics ===")
lr_def = make_pipe(LogisticRegression(max_iter=1000, random_state=42), drop_first=True).fit(train, y_train)
lr_def_prob = lr_def.predict_proba(test)[:, 1]
lr_def_pred = lr_def.predict(test)

cm = confusion_matrix(y_test, lr_def_pred)
tn, fp, fn, tp = cm.ravel()
hand_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
hand_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
hand_f1 = 2 * hand_prec * hand_rec / (hand_prec + hand_rec) if (hand_prec + hand_rec) > 0 else 0.0

lib_prec = precision_score(y_test, lr_def_pred, zero_division=0)
lib_rec = recall_score(y_test, lr_def_pred, zero_division=0)
lib_f1 = f1_score(y_test, lr_def_pred, zero_division=0)
assert abs(hand_prec - lib_prec) < 1e-9 and abs(hand_rec - lib_rec) < 1e-9 and abs(hand_f1 - lib_f1) < 1e-9
print("Hand vs library metric assertion PASSED!")
print(f"Default LR (thr=0.5) CM [[TN, FP], [FN, TP]]: {cm.tolist()}")
print(f"Default LR -> Prec={lib_prec:.4f}, Rec={lib_rec:.4f}, F1={lib_f1:.4f}")

five_df = pd.DataFrame({
    "order_id": test["order_id"].head(5).values,
    "pred_class_05": lr_def_pred[:5],
    "pred_prob": np.round(lr_def_prob[:5], 4),
    "actual": y_test[:5],
})
print("First 5 test orders (class prediction vs probability):")
print(five_df.to_string(index=False))

lr_bal = make_pipe(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42), drop_first=True).fit(train, y_train)
lr_bal_pred = lr_bal.predict(test)
print(f"Balanced LR (thr=0.5) CM: {confusion_matrix(y_test, lr_bal_pred).tolist()}")
print(f"Balanced LR -> Prec={precision_score(y_test, lr_bal_pred):.4f}, "
      f"Rec={recall_score(y_test, lr_bal_pred):.4f}, F1={f1_score(y_test, lr_bal_pred):.4f}")

# ---- Task 12: 5-approach 5-fold Stratified CV comparison ----
print("\n=== TASK 12: Five-Approach Stratified 5-Fold CV ===")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "prec": make_scorer(precision_score, zero_division=0),
    "rec": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}
pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

candidates = [
    ("LogReg (default)", make_pipe(LogisticRegression(max_iter=1000, random_state=42), drop_first=True)),
    ("LogReg (balanced)", make_pipe(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42), drop_first=True)),
    ("LogReg + SMOTE", ImbPipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(drop_first=True)),
        ("smote", SMOTE(random_state=42)),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])),
    ("RandomForest (balanced)", make_pipe(
        RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=1),
        drop_first=False,
    )),
    ("XGBoost (scale_pos_weight)", make_pipe(
        XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, scale_pos_weight=pos_weight, base_score=0.5,
                      eval_metric="logloss", random_state=42, n_jobs=1),
        drop_first=False,
    )),
]

cv_rows = []
for name, pipe in candidates:
    res = cross_validate(pipe, train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    cv_rows.append({
        "approach": name,
        "precision": round(float(res["test_prec"].mean()), 4),
        "recall": round(float(res["test_rec"].mean()), 4),
        "f1": round(float(res["test_f1"].mean()), 4),
        "pr_auc_mean": round(float(res["test_pr_auc"].mean()), 4),
        "pr_auc_std": round(float(res["test_pr_auc"].std()), 4),
        "roc_auc": round(float(res["test_roc_auc"].mean()), 4),
    })

cv_df = pd.DataFrame(cv_rows)
print(cv_df.to_string(index=False))

sorted_cv = cv_df.sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)
best_name = sorted_cv.loc[0, "approach"]
best_pr = sorted_cv.loc[0, "pr_auc_mean"]
second_pr = sorted_cv.loc[1, "pr_auc_mean"]
best_std = sorted_cv.loc[0, "pr_auc_std"]
print(f"\nBest by mean CV PR-AUC: {best_name} ({best_pr:.4f} +/- {best_std:.4f}); "
      f"gap to #2 = {best_pr - second_pr:.4f} (< 1 std? {best_pr - second_pr < best_std})")

best_pipe = dict(candidates)[best_name]

# ---- Task 13: Interpretable decision tree, pruning, and root Gini assertion ----
print("\n=== TASK 13: Decision Tree & Pruning ===")
prep_tree = make_preprocessor(drop_first=False)
X_tr_dt = prep_tree.fit_transform(build_features(train, freq_counts))
X_te_dt = prep_tree.transform(build_features(test, freq_counts))
dt_feat_names = list(prep_tree.get_feature_names_out())

dt_unpruned = DecisionTreeClassifier(criterion="gini", random_state=42).fit(X_tr_dt, y_train)
dt_pruned = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=20, random_state=42).fit(X_tr_dt, y_train)

for label, dt in [("Unpruned DT", dt_unpruned), ("Pruned DT (depth<=4)", dt_pruned)]:
    tr_pr = average_precision_score(y_train, dt.predict_proba(X_tr_dt)[:, 1])
    te_pr = average_precision_score(y_test, dt.predict_proba(X_te_dt)[:, 1])
    print(f"{label:22s} -> train PR-AUC={tr_pr:.4f} | test PR-AUC={te_pr:.4f} | gap={tr_pr - te_pr:.4f}")

p1 = float(y_train.mean())
p0 = 1.0 - p1
manual_root_gini = 1.0 - (p0 ** 2 + p1 ** 2)
tree_root_gini = float(dt_pruned.tree_.impurity[0])
assert abs(manual_root_gini - tree_root_gini) < 1e-9
print(f"Root Gini check PASSED: manual={manual_root_gini:.9f} == tree_.impurity[0]={tree_root_gini:.9f}")
print("\nPruned Decision Tree rules (depth <= 4):")
print(export_text(dt_pruned, feature_names=dt_feat_names, max_depth=4))

# ---- Task 14: Threshold tuning by business cost (FN=120 INR, FP=15 INR) ----
print("\n=== TASK 14: Business-Cost Threshold Sweep ===")
oof_probs = cross_val_predict(best_pipe, train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]

def expected_cost_per_1k(y_true, y_pred):
    tn_, fp_, fn_, tp_ = confusion_matrix(y_true, y_pred).ravel()
    return (120.0 * fn_ + 15.0 * fp_) * 1000.0 / len(y_true)

best_thr, best_oof_cost = 0.50, np.inf
for thr in np.round(np.arange(0.05, 0.96, 0.01), 2):
    cost = expected_cost_per_1k(y_train, (oof_probs >= thr).astype(int))
    if cost < best_oof_cost:
        best_oof_cost = cost
        best_thr = float(thr)

print(f"Lowest OOF expected cost threshold: {best_thr:.2f} (OOF cost = INR {best_oof_cost:.2f} / 1,000 orders)")

# Fit chosen pipeline on full training set and evaluate ONCE on test at best_thr and 0.50
best_pipe.fit(train, y_train)
test_probs = best_pipe.predict_proba(test)[:, 1]
test_pr_auc = average_precision_score(y_test, test_probs)
test_roc_auc = roc_auc_score(y_test, test_probs)

for label, thr in [(f"Chosen thr={best_thr:.2f}", best_thr), ("Default thr=0.50", 0.50)]:
    preds = (test_probs >= thr).astype(int)
    c_1k = expected_cost_per_1k(y_test, preds)
    cm_t = confusion_matrix(y_test, preds).tolist()
    print(f"Test ({label}) -> Cost/1k=INR {c_1k:.2f} | Prec={precision_score(y_test, preds, zero_division=0):.4f} "
          f"| Rec={recall_score(y_test, preds, zero_division=0):.4f} | CM={cm_t}")
print(f"Chosen model test PR-AUC={test_pr_auc:.4f} | test ROC-AUC={test_roc_auc:.4f}")

with open("models/cancel_threshold.json", "w") as f:
    json.dump({
        "chosen_model": best_name,
        "threshold": best_thr,
        "cost_fn_inr": 120,
        "cost_fp_inr": 15,
        "oof_cost_per_1000_inr": round(best_oof_cost, 2),
        "test_cost_per_1000_inr": round(expected_cost_per_1k(y_test, (test_probs >= best_thr).astype(int)), 2),
        "test_pr_auc": round(float(test_pr_auc), 4),
        "test_roc_auc": round(float(test_roc_auc), 4),
    }, f, indent=2)

# ---- Task 15: SHAP TreeExplainer + additivity assertion ----
print("\n=== TASK 15: SHAP TreeExplainer & Additivity Check ===")
xgb_for_shap = best_pipe if "XGBoost" in best_name else dict(candidates)["XGBoost (scale_pos_weight)"].fit(train, y_train)
X_te_xgb = xgb_for_shap[:-1].transform(test)
xgb_model = xgb_for_shap.named_steps["model"]
xgb_names = list(xgb_for_shap.named_steps["prep"].get_feature_names_out())
xgb_probs = xgb_for_shap.predict_proba(test)[:, 1]

explainer = shap.TreeExplainer(xgb_model)
shap_vals = explainer.shap_values(X_te_xgb)
base_val = float(np.atleast_1d(explainer.expected_value)[0])

mean_abs_shap = pd.Series(np.abs(shap_vals).mean(axis=0), index=xgb_names).sort_values(ascending=False).head(5)
print("Top 5 global features by mean |SHAP|:")
print(mean_abs_shap.round(4))

order_ranks = np.argsort(xgb_probs)
pick_indices = {
    "highest_risk": int(order_ranks[-1]),
    "median_risk": int(order_ranks[len(order_ranks) // 2]),
    "lowest_risk": int(order_ranks[0]),
}

for tag, idx in pick_indices.items():
    sv = shap_vals[idx]
    raw_margin = float(xgb_model.predict(X_te_xgb[idx:idx + 1], output_margin=True)[0])
    recon = base_val + float(sv.sum())
    diff = abs(recon - raw_margin)
    assert diff < 1e-4, f"SHAP additivity failed for {tag}: diff={diff}"

    top3 = pd.Series(sv, index=xgb_names).reindex(
        pd.Series(np.abs(sv), index=xgb_names).sort_values(ascending=False).head(3).index
    )
    print(f"\n[{tag}] order_id={int(test.iloc[idx]['order_id'])} | prob={xgb_probs[idx]:.4f} | "
          f"base={base_val:.4f} | sum_shap={sv.sum():+.4f} | raw_margin={raw_margin:.4f} | diff={diff:.2e}")
    print("Top 3 SHAP contributions:", {k: round(float(v), 4) for k, v in top3.items()})

# ---- Task 16: Save models/cancel_pipeline.joblib (< 25 MB) ----
pipe_path = "models/cancel_pipeline.joblib"
joblib.dump(best_pipe, pipe_path, compress=3)
size_mb = os.path.getsize(pipe_path) / (1024 * 1024)
assert size_mb < 25.0
reloaded = joblib.load(pipe_path)
assert np.allclose(reloaded.predict_proba(test.head(5)), best_pipe.predict_proba(test.head(5)))
print(f"\nSaved {pipe_path} ({size_mb:.4f} MB) and models/cancel_threshold.json (reload check passed).")