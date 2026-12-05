import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, ".")

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from guardrails.safety import check_prompt_injection, redact_pii, validate_order_payload
from src.rag import PolicyRAG

os.makedirs("logs", exist_ok=True)
LOG_PATH = "logs/predictions.jsonl"

app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0")

# ---- Load trained models and data once at startup ----
eta_pipe = joblib.load("models/eta_model.joblib")
cancel_pipe = joblib.load("models/cancel_model.joblib")
with open("models/cancel_model_meta.json", encoding="utf-8") as f:
    CANCEL_THRESHOLD = float(json.load(f)["decision_threshold"])

anom_pipe = joblib.load("models/anomaly_iforest.joblib")
rec_bundle = joblib.load("models/recommender_svd.joblib")
rest_df = pd.read_csv("data/restaurants.csv")
ticket_clf = joblib.load("models/ticket_classifier.joblib")
policy_rag = PolicyRAG(mode="hybrid_synonyms")

USER_TO_IDX = {u: idx for idx, u in enumerate(rec_bundle["user_ids"])}
ITEM_IDS = rec_bundle["item_ids"]
R_PRED = rec_bundle["R_pred"]
OBSERVED = rec_bundle["observed"]


def _log_event(endpoint: str, payload: dict):
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        **payload,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


class OrderRequest(BaseModel):
    restaurant_id: int = 1
    order_ts: str = "2026-04-15 20:00"
    city: str = "Bengaluru"
    items: int = 2
    order_value_inr: float = 450.0
    distance_km: float = 4.2
    prep_time_min: float = 18.0
    rider_load: int = 2
    weather: str = "clear"
    payment_mode: str = "upi"
    promo_used: int = 0


class SupportRequest(BaseModel):
    query: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": ["eta_model", "cancel_model", "anomaly_iforest", "recommender", "ticket_classifier", "policy_rag"],
    }


@app.post("/predict/order")
def predict_order(req: OrderRequest):
    data = req.model_dump()
    ok, reason = validate_order_payload(data)
    if not ok:
        raise HTTPException(status_code=422, detail=reason)

    df = pd.DataFrame([data])
    eta_min = round(float(eta_pipe.predict(df)[0]), 2)
    cancel_prob = round(float(cancel_pipe.predict_proba(df)[0, 1]), 4)
    cancel_flag = bool(cancel_prob >= CANCEL_THRESHOLD)

    anom_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    is_anomaly = bool(anom_pipe.predict(df[anom_cols])[0] == -1)

    result = {
        "eta_min": eta_min,
        "cancel_prob": cancel_prob,
        "cancel_threshold": CANCEL_THRESHOLD,
        "cancel_flag": cancel_flag,
        "is_anomaly": is_anomaly,
    }
    _log_event("/predict/order", result)
    return result


@app.get("/recommend/{user_id}")
def recommend(user_id: int, top_k: int = 5):
    if top_k < 1 or top_k > 20:
        raise HTTPException(status_code=422, detail="top_k must be between 1 and 20")

    if user_id not in USER_TO_IDX:
        popular = rest_df[rest_df["restaurant_id"].isin(ITEM_IDS)].sort_values("rating", ascending=False).head(top_k)
        return {
            "user_id": user_id,
            "cold_start": True,
            "recommendations": popular[["restaurant_id", "cuisine", "rating", "price_tier"]].to_dict(orient="records"),
        }

    u = USER_TO_IDX[user_id]
    scores = R_PRED[u].copy()
    scores[OBSERVED[u] == 1.0] = -np.inf
    top_cols = np.argsort(scores)[::-1][:top_k]

    recs = pd.DataFrame({
        "restaurant_id": [int(ITEM_IDS[c]) for c in top_cols],
        "pred_rating": [round(float(R_PRED[u, c]), 2) for c in top_cols],
    }).merge(rest_df[["restaurant_id", "cuisine", "rating", "price_tier"]], on="restaurant_id")

    return {
        "user_id": user_id,
        "cold_start": False,
        "recommendations": recs.to_dict(orient="records"),
    }


@app.post("/support/ask")
def support_ask(req: SupportRequest):
    safe_query = redact_pii(req.query.strip())
    is_safe, reason = check_prompt_injection(safe_query)
    if not is_safe:
        raise HTTPException(status_code=400, detail=reason)

    probs = ticket_clf.predict_proba([safe_query])[0]
    max_p = float(probs.max())
    category = str(ticket_clf.classes_[int(probs.argmax())]) if max_p >= 0.35 else "out_of_scope / general"

    rag_resp = policy_rag.answer(safe_query)
    result = {
        "query_redacted": safe_query,
        "category": category,
        "category_confidence": round(max_p, 4),
        "grounded": rag_resp["grounded"],
        "citations": rag_resp["citations"],
        "answer": rag_resp["answer"],
    }
    _log_event("/support/ask", {"category": category, "grounded": rag_resp["grounded"], "citations": rag_resp["citations"]})
    return result