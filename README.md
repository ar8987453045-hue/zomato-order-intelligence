# Zomato Order Intelligence (Synthetic Capstone)

All data is synthetic, produced by `data/generate_data.py`. No real Zomato data is used.

## orders.csv data dictionary

| Column | Type | Meaning |
|---|---|---|
| order_id | int | Unique order identifier |
| customer_id | int | Links to customers.csv |
| restaurant_id | int | Links to restaurants.csv |
| order_ts | text → datetime | When the order was placed (two date formats in raw data) |
| city | text | Customer city (messy spelling/case in raw data) |
| items | int | Number of items in the basket |
| order_value_inr | float | Order value in rupees (some stored as text like "INR 1,240") |
| distance_km | float | Restaurant-to-customer distance |
| prep_time_min | float | Food preparation time in minutes |
| rider_load | int | Number of other orders the rider is handling |
| weather | text | clear, rain, heavy_rain (or missing) |
| payment_mode | text | upi, card, cod, wallet |
| promo_used | 0/1 | Whether a promo code was applied |
| delivery_time_min | float | Delivery time in minutes (the ETA target) |
| cancelled | 0/1 | Whether the order was cancelled (the cancellation target) |
| refund_issued | 0/1 | Whether a refund was issued (a leaky column, see Part B) |

## Other files

- `restaurants.csv`: 240 restaurants with cuisine, rating, average prep time, price tier.
- `customers.csv`: 1,800 customers with behavioural features for segmentation.
- `interactions.csv`: user-restaurant ratings for the recommender (separate user ids from customers.csv).
- `tickets.csv`: 600 support tickets with six categories.
- `help_center.json`: 18 policy documents for the support assistant.
- `golden_set.json`: 16 test questions with their correct document.
- `anomaly_truth.csv`: ids of the injected abnormal orders (answer key for Part C).

## How to run Part A

```
python scripts/partA_clean_and_audit.py

```

## How to run the full pipeline

Activate the virtual environment:

```powershell
.venv\Scripts\Activate.ps1
```

Run the stages in order:

```powershell
# Data generation & Part A cleaning
python data/generate_data.py
python scripts/partA_clean_and_audit.py

# Part B: ETA regression, cancellation classifier, PyTorch neural network
python scripts/partB_eta_model.py
python scripts/partB_cancel_model.py
python scripts/partB_nn_model.py

# Part C: Segmentation, anomaly detection, recommender
python scripts/partC_segmentation.py
python scripts/partC_anomalies.py
python scripts/partC_recommender.py

# Part D: Ticket classifier & grounded policy RAG
python scripts/partD_ticket_classifier.py
python scripts/partD_rag.py

# Part E: MLOps gates, drift monitoring, API tests, and live server
python mlops/release_gate.py
python mlops/monitoring.py
pytest -v
uvicorn app.main:app --reload
```

Once `uvicorn` is running, open **`http://127.0.0.1:8000/docs`** in your browser to test `/predict/order`, `/recommend/{user_id}`, and `/support/ask` interactively.