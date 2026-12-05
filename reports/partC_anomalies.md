# Part C, Task 2: Anomaly Detection

## 1. Setup and anti-leakage protocol

- **Input:** `11,960` cleaned orders from `src.cleaning.clean_orders(raw)` (`120 / 120` injected anomalies from `data/anomaly_truth.csv` are present).
- **Features:** `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load` (median-imputed and `StandardScaler`-scaled).
- **Protocol:** All detectors run **unsupervised** without accessing `data/anomaly_truth.csv`; truth labels are used strictly for final scoring.

## 2. Detector comparison against `data/anomaly_truth.csv`

| Detector | Flagged | TP | FP | FN | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Z-score all 5 cols (`> 3`) | 365 | 120 | 245 | 0 | 0.3288 | 1.0000 | 0.4948 | 1.0000 | 1.0000 |
| Z-score basket (`> 3`) | 120 | 120 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Isolation Forest (`c=0.01`)** | **120** | **118** | **2** | **2** | **0.9833** | **0.9833** | **0.9833** | **1.0000** | **0.9995** |
| LOF (`k=20, c=0.01`) | 120 | 1 | 119 | 119 | 0.0083 | 0.0083 | 0.0083 | 0.4733 | 0.0104 |

## 3. Key findings

- **Why LOF failed:** The `120` anomalous orders (`25–40` items, `₹14,000–₹40,000`) form their own dense cluster; when `k=20`, an anomaly's neighbors are other anomalies with similar density, hiding them from LOF.
- **Why Isolation Forest succeeded:** Tree partitions isolate far-away groups near the root regardless of cluster size (`F1 = 0.9833`, `PR-AUC = 0.9995`).
- **Top flagged examples:** Orders `104492` (`31` items, `₹36,051`), `102017` (`30` items, `₹30,955`), and `103900` (`37` items, `₹22,507`)—all verified true anomalies.
- **Saved artifacts:** `models/anomaly_iforest.joblib`, `experiments/detected_anomalies.csv`, and `experiments/anomaly_comparison.csv`.