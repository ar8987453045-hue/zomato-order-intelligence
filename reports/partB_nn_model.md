# Part B, Stage 3: PyTorch Neural Network (Cancellation Classifier)

## 1. Architecture and training setup

- **Inputs and split:** Same leak-free features (`src/features.py`, `32` scaled/one-hot columns) on a stratified 80/20 split of `train.csv` (`7,654` train / `1,914` validation). Frequency counts and `StandardScaler` + `OneHotEncoder(drop="first")` were fitted on the 80% training split only.
- **Model (`CancelMLP`):** `32 → 64 (BatchNorm + ReLU + Dropout 0.3) → 32 (BatchNorm + ReLU + Dropout 0.2) → 1` logit.
- **Optimization:** `BCEWithLogitsLoss`, `AdamW(lr=1e-3, weight_decay=1e-4)`, batch size `128`, early stopping (`patience=10`) monitoring validation PR-AUC.

## 2. Training curve and threshold tuning

| Epoch | Train loss | Val loss | Val ROC-AUC | Val PR-AUC |
|---:|---:|---:|---:|---:|
| 1 | 0.4839 | 0.3936 | 0.6997 | 0.1516 |
| 5 | 0.2185 | 0.2113 | 0.7879 | 0.2908 |
| 10 | 0.2060 | 0.2041 | 0.7850 | 0.3065 |
| 15 | 0.1983 | 0.2042 | 0.7896 | 0.2955 |

- **Best checkpoint:** **Epoch 9** (`val PR-AUC = 0.3269`); stopped early at epoch 19.
- **Validation threshold tuning:** Default `0.50` gave `F1 = 0.0000`. Lowering the threshold to **`0.20`** maximized validation F1 at **`0.3660`** (`precision = 0.3094`, `recall = 0.4480`).

## 3. Stage 2 vs. Stage 3 comparison (locked test set, 2,392 rows)

| Model | Threshold | ROC-AUC | PR-AUC | Brier | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 2: `XGBClassifier` (tuned) | 0.20 | **0.8044** | **0.3511** | **0.0516** | **0.3315** | 0.3822 | **0.3550** |
| Stage 3: PyTorch `CancelMLP` | 0.20 | 0.7974 | 0.3282 | 0.0542 | 0.2874 | **0.4522** | 0.3515 |

- **NN confusion matrix (`[[TN, FP], [FN, TP]]`):** `[[2059, 176], [86, 71]]` (Accuracy `0.8905`).
- **Decision:** Keep Stage 2 **`XGBClassifier`** as the production cancellation champion because it leads on ROC-AUC, PR-AUC, calibration (Brier), and F1, while `CancelMLP` is saved as a competitive neural baseline.

## 4. Saved artifacts

- `models/cancel_nn.pt` (model state dict, `input_dim=32`, `threshold=0.20`, `best_epoch=9`; verified with `torch.load(..., weights_only=True)`).
- `models/cancel_nn_prep.joblib`, `models/cancel_nn_meta.json`, and `experiments/nn_comparison.csv`.