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
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.features import build_features, make_preprocessor

np.random.seed(42)
torch.manual_seed(42)
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# ---- Load Stage 2 split & preprocessing (dense arrays) ----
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

freq_counts = train["restaurant_id"].value_counts().to_dict()
prep = make_preprocessor(drop_first=False)

X_sub = np.asarray(prep.fit_transform(build_features(train_sub, freq_counts)), dtype=np.float32)
X_val = np.asarray(prep.transform(build_features(val_sub, freq_counts)), dtype=np.float32)
X_test = np.asarray(prep.transform(build_features(test, freq_counts)), dtype=np.float32)
in_dim = X_sub.shape[1]

# ---- Task 17: nn.Module (BN before ReLU, no BN/ReLU on output, He init, param count check) ----
class CancelMLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.fc1 = nn.Linear(n_in, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()
        self.out = nn.Linear(32, 1)

        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.relu1(self.bn1(self.fc1(x)))
        x = self.relu2(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)

model = CancelMLP(in_dim)
formula_params = (in_dim * 64 + 64) + (2 * 64) + (64 * 32 + 32) + (2 * 32) + (32 * 1 + 1)
actual_params = sum(p.numel() for p in model.parameters())
assert formula_params == actual_params, f"{formula_params} != {actual_params}"
print(f"=== TASK 17: Parameter count PASSED ===\nInput dim={in_dim} | Formula={formula_params} == numel()={actual_params}")

# ---- Task 18 & 19: Weighted BCE loss, Adam, DataLoader (batch_size=256, shuffle=True) ----
pos_weight_val = float((y_sub == 0).sum() / (y_sub == 1).sum())
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

train_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_sub), torch.from_numpy(y_sub)),
    batch_size=256,
    shuffle=True,
)
X_val_t = torch.from_numpy(X_val)
y_val_t = torch.from_numpy(y_val)

# ---- Task 20: LR scheduler, early stopping (patience=8, cap=60), save state_dict, reload check ----
best_val_pr = -1.0
best_epoch = 0
best_state = copy.deepcopy(model.state_dict())
wait = 0
epoch_rows = []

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

    val_pr = float(average_precision_score(y_val, val_probs))
    cur_lr = float(optimizer.param_groups[0]["lr"])
    epoch_rows.append({
        "epoch": epoch,
        "train_loss": round(train_loss, 4),
        "val_loss": round(val_loss, 4),
        "val_pr_auc": round(val_pr, 4),
        "lr": cur_lr,
    })

    scheduler.step(val_pr)

    if val_pr > best_val_pr:
        best_val_pr = val_pr
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1
        if wait >= 8:
            print(f"\nEarly stopping triggered at epoch {epoch} (best epoch={best_epoch}, best val PR-AUC={best_val_pr:.4f})")
            break

epoch_df = pd.DataFrame(epoch_rows)
print("\n=== TASK 20: Epoch Table (Markdown) ===")
print("| epoch | train_loss | val_loss | val_pr_auc | lr |")
print("|---:|---:|---:|---:|---:|")
for _, r in epoch_df.iterrows():
    print(f"| {int(r['epoch'])} | {r['train_loss']:.4f} | {r['val_loss']:.4f} | {r['val_pr_auc']:.4f} | {r['lr']:.6g} |")

# Save best weights ONLY via state_dict, reload into fresh model, and assert logits match < 1e-6
mlp_path = "models/cancel_mlp.pt"
torch.save(best_state, mlp_path)

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    orig_val_logits = model(X_val_t)
    val_probs_best = torch.sigmoid(orig_val_logits).numpy()

fresh_model = CancelMLP(in_dim)
fresh_model.load_state_dict(torch.load(mlp_path, weights_only=True))
fresh_model.eval()
with torch.no_grad():
    reloaded_val_logits = fresh_model(X_val_t)

max_logit_diff = float(torch.max(torch.abs(orig_val_logits - reloaded_val_logits)).item())
assert max_logit_diff < 1e-6, f"Logit mismatch: {max_logit_diff}"
print(f"\nCheckpoint reload assertion PASSED (max val logit diff = {max_logit_diff:.2e} < 1e-6)")

# ---- Task 21: Cost-based threshold on validation set & test comparison vs Stage 2 ----
def cost_per_1k(y_true, y_pred):
    tn_, fp_, fn_, tp_ = confusion_matrix(y_true, y_pred).ravel()
    return (120.0 * fn_ + 15.0 * fp_) * 1000.0 / len(y_true)

best_nn_thr, best_nn_val_cost = 0.50, np.inf
for thr in np.round(np.arange(0.05, 0.96, 0.01), 2):
    c = cost_per_1k(y_val, (val_probs_best >= thr).astype(int))
    if c < best_nn_val_cost:
        best_nn_val_cost = c
        best_nn_thr = float(thr)

with torch.no_grad():
    nn_test_probs = torch.sigmoid(fresh_model(torch.from_numpy(X_test))).numpy()
nn_test_preds = (nn_test_probs >= best_nn_thr).astype(int)

nn_test_pr = round(float(average_precision_score(y_test, nn_test_probs)), 4)
nn_test_rec = round(float(recall_score(y_test, nn_test_preds, zero_division=0)), 4)
nn_test_prec = round(float(precision_score(y_test, nn_test_preds, zero_division=0)), 4)
nn_test_cost = round(float(cost_per_1k(y_test, nn_test_preds)), 2)

# Load Stage 2 champion pipeline and its saved cost threshold
stage2_pipe = joblib.load("models/cancel_pipeline.joblib")
with open("models/cancel_threshold.json") as f:
    s2_thr = float(json.load(f)["threshold"])
s2_probs = stage2_pipe.predict_proba(test)[:, 1]
s2_preds = (s2_probs >= s2_thr).astype(int)

s2_pr = round(float(average_precision_score(y_test, s2_probs)), 4)
s2_rec = round(float(recall_score(y_test, s2_preds, zero_division=0)), 4)
s2_prec = round(float(precision_score(y_test, s2_preds, zero_division=0)), 4)
s2_cost = round(float(cost_per_1k(y_test, s2_preds)), 2)

comp = pd.DataFrame([
    {"model": "Stage 2: XGBoost (scale_pos_weight)", "threshold": s2_thr,
     "pr_auc": s2_pr, "recall": s2_rec, "precision": s2_prec, "cost_inr_per_1000": s2_cost},
    {"model": "Stage 3: PyTorch CancelMLP", "threshold": best_nn_thr,
     "pr_auc": nn_test_pr, "recall": nn_test_rec, "precision": nn_test_prec, "cost_inr_per_1000": nn_test_cost},
])
print(f"\n=== TASK 21: Test Set Comparison (NN val-tuned threshold={best_nn_thr:.2f}) ===")
print(comp.to_string(index=False))

# Save helper metadata for Part E if needed
with open("models/cancel_nn_meta.json", "w") as f:
    json.dump({
        "input_dim": in_dim,
        "param_count": actual_params,
        "best_epoch": best_epoch,
        "best_val_pr_auc": round(best_val_pr, 4),
        "nn_cost_threshold": best_nn_thr,
        "test_pr_auc": nn_test_pr,
        "test_recall": nn_test_rec,
        "test_precision": nn_test_prec,
        "test_cost_inr_per_1000": nn_test_cost,
    }, f, indent=2)