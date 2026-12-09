# Part B, Stage 3: Neural-Network Challenger in PyTorch

## Task 17 — Architecture, He initialisation, and parameter count

- **Preprocessing:** Same `train.csv` / `test.csv` split and Stage 2 full one-hot dense preprocessing (`in_dim = 37`), fitted on the 80% stratified training subset (`random_state=42`).
- **Model (`CancelMLP`):** `Linear(37, 64) → BatchNorm1d(64) → ReLU → Linear(64, 32) → BatchNorm1d(32) → ReLU → Linear(32, 1)` (no batch norm or ReLU on the output layer; linear layers initialised with Kaiming/He normal initialisation).
- **Two-way parameter count verification (asserted equal):**
  - **Analytical formula:** `(37×64 + 64) + (2×64) + (64×32 + 32) + (2×32) + (32×1 + 1) = 2432 + 128 + 2080 + 64 + 33 = 4,737`
  - **PyTorch `sum(p.numel() for p in model.parameters())`:** **`4,737`**

## Tasks 18–20 — Weighted training, LR scheduler, early stopping, and checkpoint check

- **Loss & optimiser:** `BCEWithLogitsLoss(pos_weight=neg/pos)` + `Adam(lr=1e-3)` with `DataLoader(batch_size=256, shuffle=True)`.
- **Scheduler & early stopping:** `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` and early stopping (`patience=8`, cap `60` epochs) monitoring validation PR-AUC. Best checkpoint saved at **epoch 7** (`val PR-AUC = 0.2528`); early stopping triggered at **epoch 15** after the learning rate halved from `0.001` to `0.0005` at epoch 12.

| Epoch | Train loss | Val loss | Val PR-AUC | Learning rate (`lr`) |
|---:|---:|---:|---:|---:|
| 1 | 1.3168 | 1.1653 | 0.1784 | 0.001 |
| 2 | 1.1257 | 1.1113 | 0.2153 | 0.001 |
| 3 | 1.0623 | 1.0940 | 0.2271 | 0.001 |
| 4 | 1.0235 | 1.0840 | 0.2369 | 0.001 |
| 5 | 0.9959 | 1.0884 | 0.2402 | 0.001 |
| 6 | 0.9767 | 1.0906 | 0.2510 | 0.001 |
| **7** | **0.9579** | **1.0860** | **0.2528** | **0.001** |
| 8 | 0.9360 | 1.1005 | 0.2497 | 0.001 |
| 9 | 0.9235 | 1.1002 | 0.2469 | 0.001 |
| 10 | 0.9029 | 1.1048 | 0.2475 | 0.001 |
| 11 | 0.8867 | 1.1182 | 0.2421 | 0.001 |
| 12 | 0.8690 | 1.1174 | 0.2425 | 0.0005 |
| 13 | 0.8608 | 1.1208 | 0.2421 | 0.0005 |
| 14 | 0.8540 | 1.1243 | 0.2446 | 0.0005 |
| 15 | 0.8481 | 1.1219 | 0.2464 | 0.0005 |

- **Checkpoint reload check:** Saved best weights with `torch.save(best_state, "models/cancel_mlp.pt")`, reloaded into a fresh `CancelMLP(37)`, and verified validation logits matched within **`0.00e+00 < 1e-6`**.

## Task 21 — Test set comparison vs. Stage 2 and recommendation

Using the Stage 2 cost rule (`INR 120 * FN + INR 15 * FP` per 1,000 orders), `CancelMLP` achieved its lowest validation cost at threshold **`0.70`**.

| Model | Cost-tuned threshold | Test PR-AUC | Test Recall | Test Precision | Cost (INR / 1,000 orders) |
|---|---:|---:|---:|---:|---:|
| **Stage 2: `XGBoost (scale_pos_weight)`** | **0.64** | **0.3430** | **0.5414** | 0.2576 | **5,148.41** |
| Stage 3: PyTorch `CancelMLP` | 0.70 | 0.2950 | 0.4650 | **0.2598** | 5,518.39 |

**Recommendation:** Serve Stage 2 (`XGBoost`) in production rather than `CancelMLP`. On accuracy, `XGBoost` achieves higher test precision-recall AUC (`0.3430` vs. `0.2950`) and higher cancellation recall (`0.5414` vs. `0.4650`) at virtually identical precision (`0.2576` vs. `0.2598`). On operating cost, `XGBoost` saves **INR 369.98 per 1,000 orders** (`INR 5,148.41` vs. `INR 5,518.39`) under the `120 / 15 INR` cost structure. On interpretability, `XGBoost` provides exact `TreeExplainer` SHAP explanations (`< 1e-4` additivity) so operations teams can inspect per-order drivers (`distance_km`, `heavy_rain`, `payment_mode_cod`), whereas the two-layer MLP behaves as a black box. Keep `models/cancel_mlp.pt` only as a benchmarked neural challenger.