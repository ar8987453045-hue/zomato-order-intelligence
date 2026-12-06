# Verification Log

## 1. MLOps Release Gate (`python mlops/release_gate.py`)
- `[PASS]` ETA RMSE <= 10.325 min (`actual=4.91`)
- `[PASS]` ETA reduction >= 30% (`actual=66.71`)
- `[PASS]` Cancel ROC-AUC >= 0.75 (`actual=0.8044`)
- `[PASS]` Cancel PR-AUC >= 0.25 (`actual=0.3511`)
- `[PASS]` RAG Recall@1 >= 0.80 (`actual=1.0`)

## 2. Drift Monitoring (`python mlops/monitoring.py`)
- `distance_km` PSI = `0.0031` (`OK`)
- `prep_time_min` PSI = `0.0030` (`OK`)
- `rider_load` PSI = `0.0009` (`OK`)
- `order_value_inr` PSI = `0.0017` (`OK`)
- Prediction Drift (ETA) PSI = `0.0043` (`mean_train=53.92 min`, `mean_test=53.83 min`)

## 3. API & Guardrails Test Suite (`pytest -v`)
- `test_health` — PASSED
- `test_predict_normal_and_anomalous_order` — PASSED
- `test_predict_invalid_bounds_rejected` — PASSED
- `test_recommend_known_and_cold_start` — PASSED
- `test_support_rag_guardrails_and_pii` — PASSED
- Total: **5/5 PASSED**