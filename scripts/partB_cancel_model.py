import os
import sys
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from src.features import build_features, make_preprocessor

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict

import json
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

os.makedirs("reports", exist_ok=True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

TARGET = "cancelled"
y_train = train[TARGET].to_numpy()
y_test = test[TARGET].to_numpy()

print(f"Train rows: {len(train)} | Cancelled: {y_train.sum()} ({y_train.mean():.4%})")
print(f"Test rows:  {len(test)}  | Cancelled: {y_test.sum()} ({y_test.mean():.4%})")

freq_counts = train["restaurant_id"].value_counts().to_dict()   # training only

def make_pipe(model, drop_first=True):
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(drop_first=drop_first)),
        ("model", model),
    ])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "acc": "accuracy",
    "prec": make_scorer(precision_score, zero_division=0),
    "rec": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}

def eval_cv(name, model, drop_first=True):
    res = cross_validate(make_pipe(model, drop_first=drop_first), train, y_train,
                         cv=cv, scoring=scoring, n_jobs=-1)
    return {
        "model": name,
        "roc_auc": round(float(res["test_roc_auc"].mean()), 4),
        "pr_auc": round(float(res["test_pr_auc"].mean()), 4),
        "accuracy": round(float(res["test_acc"].mean()), 4),
        "precision": round(float(res["test_prec"].mean()), 4),
        "recall": round(float(res["test_rec"].mean()), 4),
        "f1": round(float(res["test_f1"].mean()), 4),
    }

rows = [
    eval_cv("Dummy (most_frequent)", DummyClassifier(strategy="most_frequent")),
    eval_cv("LogReg (unweighted)", LogisticRegression(max_iter=1000, random_state=42)),
    eval_cv("LogReg (balanced)", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
]

cv_table = pd.DataFrame(rows)
print("\n5-fold Stratified CV (training set only):")
print(cv_table.to_string(index=False))

# Inspect top drivers from Logistic Regression (fitted on train only)
lr_pipe = make_pipe(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
lr_pipe.fit(train, y_train)
feat_names = lr_pipe.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(lr_pipe.named_steps["model"].coef_[0], index=feat_names)
top5 = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(5)
print("\nTop 5 cancellation log-odds drivers (balanced LogReg):")
print(top5.round(3))

# ---- step 2: SMOTE, Random Forest, and XGBoost (5-fold Stratified CV) ----
def eval_pipe_cv(name, pipe):
    res = cross_validate(pipe, train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    return {
        "model": name,
        "roc_auc": round(float(res["test_roc_auc"].mean()), 4),
        "pr_auc": round(float(res["test_pr_auc"].mean()), 4),
        "accuracy": round(float(res["test_acc"].mean()), 4),
        "precision": round(float(res["test_prec"].mean()), 4),
        "recall": round(float(res["test_rec"].mean()), 4),
        "f1": round(float(res["test_f1"].mean()), 4),
    }

def make_smote_pipe(model, drop_first=True):
    return ImbPipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(drop_first=drop_first)),
        ("smote", SMOTE(random_state=42)),
        ("model", model),
    ])

pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
print(f"\nClass ratio neg/pos (scale_pos_weight): {pos_weight:.2f}")

step2_rows = [
    eval_pipe_cv(
        "LogReg + SMOTE",
        make_smote_pipe(LogisticRegression(max_iter=1000, random_state=42), drop_first=True),
    ),
    eval_pipe_cv(
        "RF (balanced)",
        make_pipe(RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                         class_weight="balanced", random_state=42, n_jobs=1),
                  drop_first=False),
    ),
    eval_pipe_cv(
        "RF + SMOTE",
        make_smote_pipe(RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                               random_state=42, n_jobs=1),
                        drop_first=False),
    ),
    eval_pipe_cv(
        "XGB (unweighted)",
        make_pipe(XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8,
                                eval_metric="logloss", random_state=42, n_jobs=1),
                  drop_first=False),
    ),
    eval_pipe_cv(
        "XGB (scale_pos_weight)",
        make_pipe(XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8,
                                scale_pos_weight=pos_weight,
                                eval_metric="logloss", random_state=42, n_jobs=1),
                  drop_first=False),
    ),
]

step2_table = pd.DataFrame(step2_rows)
print("\nStep 2 — Imbalance handling & tree models (5-fold Stratified CV):")
print(step2_table.to_string(index=False))

# ---- step 3: tune XGBoost (PR-AUC), tune threshold on OOF probabilities, check calibration ----
xgb_pipe = make_pipe(
    XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1),
    drop_first=False,
)
xgb_dist = {
    "model__n_estimators": [100, 150, 200, 300],
    "model__max_depth": [2, 3, 4, 5],
    "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "model__min_child_weight": [1, 3, 5, 10],
}
xgb_search = RandomizedSearchCV(
    xgb_pipe,
    param_distributions=xgb_dist,
    n_iter=20,
    cv=cv,
    scoring="average_precision",
    random_state=42,
    n_jobs=-1,
)
xgb_search.fit(train, y_train)
print("\nBest XGB params (tuned on PR-AUC):", xgb_search.best_params_)
print("Best XGB CV PR-AUC:", round(float(xgb_search.best_score_), 4))

# Out-of-fold probabilities on training set only (zero leakage)
oof_probs = cross_val_predict(
    xgb_search.best_estimator_, train, y_train, cv=cv, method="predict_proba", n_jobs=-1
)[:, 1]
print(f"Tuned XGB OOF ROC-AUC: {roc_auc_score(y_train, oof_probs):.4f}")
print(f"Tuned XGB OOF PR-AUC:  {average_precision_score(y_train, oof_probs):.4f}")
print(f"Tuned XGB OOF Brier score (lower=better calibrated): {brier_score_loss(y_train, oof_probs):.4f}")

# Compare Brier score against scale_pos_weight XGBoost (shows why reweighting distorts probabilities)
oof_probs_weighted = cross_val_predict(
    make_pipe(XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8,
                            scale_pos_weight=pos_weight, eval_metric="logloss",
                            random_state=42, n_jobs=1),
              drop_first=False),
    train, y_train, cv=cv, method="predict_proba", n_jobs=-1
)[:, 1]
print(f"Weighted XGB OOF Brier score (distorted probs):      {brier_score_loss(y_train, oof_probs_weighted):.4f}")

# Threshold sweep on OOF probabilities
thr_rows = []
for thr in np.arange(0.05, 0.55, 0.05):
    preds = (oof_probs >= thr).astype(int)
    thr_rows.append({
        "threshold": round(float(thr), 2),
        "flagged_pct": round(float(preds.mean() * 100), 2),
        "precision": round(float(precision_score(y_train, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_train, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_train, preds, zero_division=0)), 4),
    })
thr_df = pd.DataFrame(thr_rows)
print("\nThreshold sweep on OOF probabilities (training set only):")
print(thr_df.to_string(index=False))

best_thr = float(thr_df.loc[thr_df["f1"].idxmax(), "threshold"])
print(f"\nBest F1 threshold (from OOF CV): {best_thr:.2f}")

# ---- step 4: experiment log, final locked test evaluation, and save model ----
os.makedirs("experiments", exist_ok=True)
os.makedirs("models", exist_ok=True)

exp_rows = []
for _, r in cv_table.iterrows():
    exp_rows.append({
        "step": "1_baseline_cv",
        "model": r["model"],
        "split": "5-fold Stratified CV",
        "threshold": 0.50,
        "roc_auc": r["roc_auc"],
        "pr_auc": r["pr_auc"],
        "precision": r["precision"],
        "recall": r["recall"],
        "f1": r["f1"],
        "notes": "baseline / linear",
    })
for _, r in step2_table.iterrows():
    exp_rows.append({
        "step": "2_imbalance_cv",
        "model": r["model"],
        "split": "5-fold Stratified CV",
        "threshold": 0.50,
        "roc_auc": r["roc_auc"],
        "pr_auc": r["pr_auc"],
        "precision": r["precision"],
        "recall": r["recall"],
        "f1": r["f1"],
        "notes": "SMOTE inside CV or tree weighting",
    })

best_oof_preds = (oof_probs >= best_thr).astype(int)
exp_rows.append({
    "step": "3_xgb_tuned_cv",
    "model": "XGBClassifier(tuned)",
    "split": "5-fold Stratified CV",
    "threshold": best_thr,
    "roc_auc": round(float(roc_auc_score(y_train, oof_probs)), 4),
    "pr_auc": round(float(xgb_search.best_score_), 4),
    "precision": round(float(precision_score(y_train, best_oof_preds, zero_division=0)), 4),
    "recall": round(float(recall_score(y_train, best_oof_preds, zero_division=0)), 4),
    "f1": round(float(f1_score(y_train, best_oof_preds, zero_division=0)), 4),
    "notes": str(xgb_search.best_params_),
})

# Evaluate the CV-selected champion ONCE on the locked test set
champ_pipe = xgb_search.best_estimator_
test_probs = champ_pipe.predict_proba(test)[:, 1]
test_preds = (test_probs >= best_thr).astype(int)

test_roc = round(float(roc_auc_score(y_test, test_probs)), 4)
test_pr = round(float(average_precision_score(y_test, test_probs)), 4)
test_brier = round(float(brier_score_loss(y_test, test_probs)), 4)
test_acc = round(float(accuracy_score(y_test, test_preds)), 4)
test_prec = round(float(precision_score(y_test, test_preds, zero_division=0)), 4)
test_rec = round(float(recall_score(y_test, test_preds, zero_division=0)), 4)
test_f1 = round(float(f1_score(y_test, test_preds, zero_division=0)), 4)

exp_rows.append({
    "step": "4_final_champion",
    "model": "XGBClassifier(tuned)",
    "split": f"locked test set ({len(test)} rows)",
    "threshold": best_thr,
    "roc_auc": test_roc,
    "pr_auc": test_pr,
    "precision": test_prec,
    "recall": test_rec,
    "f1": test_f1,
    "notes": f"Brier={test_brier}, Acc={test_acc}",
})

exp_df = pd.DataFrame(exp_rows)
exp_df.to_csv("experiments/cancel_experiments.csv", index=False)
print("\nExperiment log saved to experiments/cancel_experiments.csv:")
print(exp_df[["step", "model", "split", "threshold", "roc_auc", "pr_auc", "precision", "recall", "f1"]].to_string(index=False))

print(f"\nFinal locked test metrics (threshold={best_thr:.2f}):")
print(f"ROC-AUC: {test_roc} | PR-AUC: {test_pr} | Brier: {test_brier} | Accuracy: {test_acc}")
print(f"Precision: {test_prec} | Recall: {test_rec} | F1: {test_f1}")
print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
print(confusion_matrix(y_test, test_preds))
print("\nClassification report:")
print(classification_report(y_test, test_preds, digits=4, zero_division=0))

# Save champion pipeline and metadata (including tuned threshold)
model_path = "models/cancel_model.joblib"
joblib.dump(champ_pipe, model_path)
loaded_pipe = joblib.load(model_path)
assert np.allclose(loaded_pipe.predict_proba(test.head(5)), champ_pipe.predict_proba(test.head(5))), "Reload mismatch!"

meta = {
    "champion_model": "XGBClassifier(tuned)",
    "best_params": xgb_search.best_params_,
    "decision_threshold": best_thr,
    "test_roc_auc": test_roc,
    "test_pr_auc": test_pr,
    "test_brier": test_brier,
    "test_precision": test_prec,
    "test_recall": test_rec,
    "test_f1": test_f1,
    "n_train": len(train),
    "n_test": len(test),
}
with open("models/cancel_model_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print(f"Saved champion pipeline to {model_path} (reload check passed).")