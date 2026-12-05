import copy
import json
import os
import sys
sys.path.insert(0, ".")

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from src.features import build_features, make_preprocessor

# ---- reproducibility ----
np.random.seed(42)
torch.manual_seed(42)
os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)

# ---- 1. load data and make a leak-free 80/20 stratified validation split ----
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
TARGET = "cancelled"

tr_idx, val_idx = train_test_split(
    np.arange(len(train)),
    test_size=0.2,
    stratify=train[TARGET].to_numpy(),
    random_state=42,
)
train_sub = train.iloc[tr_idx]
val_sub = train.iloc[val_idx]

y_sub = train_sub[TARGET].to_numpy(dtype=np.float32)
y_val = val_sub[TARGET].to_numpy(dtype=np.float32)
y_test = test[TARGET].to_numpy(dtype=np.float32)

# Fit frequency counts and preprocessing on train_sub ONLY
freq_counts = train_sub["restaurant_id"].value_counts().to_dict()
prep = make_preprocessor(drop_first=True)

X_sub = prep.fit_transform(build_features(train_sub, freq_counts)).astype(np.float32)
X_val = prep.transform(build_features(val_sub, freq_counts)).astype(np.float32)
X_test = prep.transform(build_features(test, freq_counts)).astype(np.float32)

print(f"NN input shape: train={X_sub.shape}, val={X_val.shape}, test={X_test.shape}")

train_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_sub), torch.from_numpy(y_sub)),
    batch_size=128,
    shuffle=True,
)

# ---- 2. define PyTorch tabular MLP ----
class CancelMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

model = CancelMLP(X_sub.shape[1])
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

# ---- 3. training loop with early stopping on validation PR-AUC ----
best_val_pr = -1.0
best_epoch = 0
best_state = copy.deepcopy(model.state_dict())
patience = 10
wait = 0
history = []

X_val_t = torch.from_numpy(X_val)
y_val_t = torch.from_numpy(y_val)

for epoch in range(1, 61):
    model.train()
    running_loss = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        running_loss += float(loss.item()) * len(xb)
    train_loss = running_loss / len(X_sub)

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_t)
        val_loss = float(criterion(val_logits, y_val_t).item())
        val_probs = torch.sigmoid(val_logits).numpy()

    val_roc = float(roc_auc_score(y_val, val_probs))
    val_pr = float(average_precision_score(y_val, val_probs))
    history.append({
        "epoch": epoch,
        "train_loss": round(train_loss, 4),
        "val_loss": round(val_loss, 4),
        "val_roc_auc": round(val_roc, 4),
        "val_pr_auc": round(val_pr, 4),
    })

    if val_pr > best_val_pr:
        best_val_pr = val_pr
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1

    if epoch == 1 or epoch % 5 == 0:
        print(f"Epoch {epoch:2d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
              f"val_ROC={val_roc:.4f} | val_PR={val_pr:.4f}")

    if wait >= patience:
        print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, best val PR-AUC={best_val_pr:.4f})")
        break

# Restore best weights
model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    val_probs = torch.sigmoid(model(X_val_t)).numpy()

# ---- 4. threshold tuning on validation probabilities ----
thr_rows = []
for thr in np.arange(0.05, 0.55, 0.05):
    preds = (val_probs >= thr).astype(int)
    thr_rows.append({
        "threshold": round(float(thr), 2),
        "precision": round(float(precision_score(y_val, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_val, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_val, preds, zero_division=0)), 4),
    })
thr_df = pd.DataFrame(thr_rows)
print("\nNN validation threshold sweep:")
print(thr_df.to_string(index=False))

best_thr = float(thr_df.loc[thr_df["f1"].idxmax(), "threshold"])
print(f"\nBest NN validation F1 threshold: {best_thr:.2f}")

# ---- 5. evaluate ONCE on the locked test set ----
with torch.no_grad():
    test_probs = torch.sigmoid(model(torch.from_numpy(X_test))).numpy()
test_preds = (test_probs >= best_thr).astype(int)

nn_roc = round(float(roc_auc_score(y_test, test_probs)), 4)
nn_pr = round(float(average_precision_score(y_test, test_probs)), 4)
nn_brier = round(float(brier_score_loss(y_test, test_probs)), 4)
nn_acc = round(float(accuracy_score(y_test, test_preds)), 4)
nn_prec = round(float(precision_score(y_test, test_preds, zero_division=0)), 4)
nn_rec = round(float(recall_score(y_test, test_preds, zero_division=0)), 4)
nn_f1 = round(float(f1_score(y_test, test_preds, zero_division=0)), 4)

print(f"\nNN Final locked test metrics (threshold={best_thr:.2f}):")
print(f"ROC-AUC: {nn_roc} | PR-AUC: {nn_pr} | Brier: {nn_brier} | Accuracy: {nn_acc}")
print(f"Precision: {nn_prec} | Recall: {nn_rec} | F1: {nn_f1}")
print("\nNN Confusion matrix [[TN, FP], [FN, TP]]:")
print(confusion_matrix(y_test, test_preds))

# Compare against Stage 2 XGBoost champion
with open("models/cancel_model_meta.json") as f:
    xgb_meta = json.load(f)

comp_df = pd.DataFrame([
    {
        "model": "Stage 2: XGBClassifier (tuned)",
        "threshold": xgb_meta["decision_threshold"],
        "test_roc_auc": xgb_meta["test_roc_auc"],
        "test_pr_auc": xgb_meta["test_pr_auc"],
        "test_brier": xgb_meta["test_brier"],
        "test_precision": xgb_meta["test_precision"],
        "test_recall": xgb_meta["test_recall"],
        "test_f1": xgb_meta["test_f1"],
    },
    {
        "model": "Stage 3: PyTorch CancelMLP",
        "threshold": best_thr,
        "test_roc_auc": nn_roc,
        "test_pr_auc": nn_pr,
        "test_brier": nn_brier,
        "test_precision": nn_prec,
        "test_recall": nn_rec,
        "test_f1": nn_f1,
    },
])
comp_df.to_csv("experiments/nn_comparison.csv", index=False)
print("\nStage 2 vs Stage 3 head-to-head (locked test set):")
print(comp_df.to_string(index=False))

# ---- 6. save PyTorch weights (.pt) + preprocessor (.joblib) + verify reload ----
pt_path = "models/cancel_nn.pt"
prep_path = "models/cancel_nn_prep.joblib"

torch.save({
    "state_dict": best_state,
    "input_dim": int(X_sub.shape[1]),
    "threshold": best_thr,
    "best_epoch": best_epoch,
}, pt_path)
joblib.dump({"prep": prep, "freq_counts": freq_counts}, prep_path)

ckpt = torch.load(pt_path, weights_only=True)
reloaded = CancelMLP(ckpt["input_dim"])
reloaded.load_state_dict(ckpt["state_dict"])
reloaded.eval()
with torch.no_grad():
    check_probs = torch.sigmoid(reloaded(torch.from_numpy(X_test[:5]))).numpy()
assert np.allclose(check_probs, test_probs[:5]), "Saved PyTorch model mismatch!"

nn_meta = {
    "model": "PyTorch CancelMLP",
    "best_epoch": best_epoch,
    "decision_threshold": best_thr,
    "test_roc_auc": nn_roc,
    "test_pr_auc": nn_pr,
    "test_brier": nn_brier,
    "test_precision": nn_prec,
    "test_recall": nn_rec,
    "test_f1": nn_f1,
    "history": history,
}
with open("models/cancel_nn_meta.json", "w") as f:
    json.dump(nn_meta, f, indent=2)

print(f"\nSaved PyTorch model to {pt_path} and preprocessor to {prep_path} (reload check passed).")