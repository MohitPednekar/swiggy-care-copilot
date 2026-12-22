
from pathlib import Path
import re

import pandas as pd

from src.predict import predict_one
from src.policy_retrieval import retrieve


# ---------- File paths ----------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ORDERS_FILE = PROJECT_ROOT / "data" / "processed" / "orders_clean.csv"
MODEL_DATA_FILE = PROJECT_ROOT / "data" / "processed" / "orders_model.csv"


# ---------- Load order data ----------

def load_orders():
    """Load cleaned order data."""
    if not ORDERS_FILE.exists():
        raise FileNotFoundError(f"Order dataset not found: {ORDERS_FILE}")

    return pd.read_csv(ORDERS_FILE)


def load_model_orders():
    """Load order data used for refund-risk prediction."""
    if not MODEL_DATA_FILE.exists():
        raise FileNotFoundError(
            f"Model dataset not found: {MODEL_DATA_FILE}"
        )

    return pd.read_csv(MODEL_DATA_FILE)


# ---------- Tool 1: Order lookup ----------

def get_order_details(order_id):
    """Retrieve details for a valid order ID."""

    if not isinstance(order_id, str):
        return {"error": "Order ID must be text."}

    order_id = order_id.strip().upper()

    if not re.fullmatch(r"ORD\d{6}", order_id):
        return {"error": "Invalid order ID format."}

    orders = load_orders()

    match = orders[orders["order_id"] == order_id]

    if match.empty:
        return {"error": "Order not found."}

    order = match.iloc[0]

    delay = int(
        order["actual_delivery_min"] - order["promised_eta_min"]
    )

    return {
        "order_id": order_id,
        "customer_id": str(order["customer_id"]),
        "city": str(order["city"]),
        "membership_level": str(order["membership_level"]),
        "payment_mode": str(order["payment_mode"]),
        "order_value_inr": int(order["order_value_inr"]),
        "promised_eta_min": int(order["promised_eta_min"]),
        "actual_delivery_min": int(order["actual_delivery_min"]),
        "delay_minutes": delay,
        "refund_requested": int(order["refund_requested"])
    }


# ---------- Tool 2: Delay compensation ----------

def check_delay_compensation(order_id):
    """Calculate compensation using policy P01."""

    details = get_order_details(order_id)

    if "error" in details:
        return details

    delay = details["delay_minutes"]

    if delay >= 60:
        compensation = 100
    elif delay >= 30:
        compensation = 50
    else:
        compensation = 0

    return {
        "order_id": details["order_id"],
        "delay_minutes": delay,
        "compensation_inr": compensation,
        "policy_id": "P01",
        "message": (
            f"Eligible for INR {compensation} wallet credit."
            if compensation > 0
            else "No delay compensation under policy P01."
        )
    }


# ---------- Tool 3: Refund-risk prediction ----------

def predict_refund_risk(order_id):
    """Predict refund risk for an existing order."""

    if not isinstance(order_id, str):
        return {"error": "Order ID must be text."}

    order_id = order_id.strip().upper()

    if not re.fullmatch(r"ORD\d{6}", order_id):
        return {"error": "Invalid order ID format."}

    orders = load_model_orders()

    match = orders[orders["order_id"] == order_id]

    if match.empty:
        return {"error": "Order not found."}

    order = match.iloc[0].to_dict()

    # Use the exact feature preparation and prediction pipeline.
    result = predict_one(order, version="v2")

    return {
        "order_id": order_id,
        **result
    }


# ---------- Tool 4: Policy search ----------

def search_policy(query, k=3):
    """Retrieve relevant policy sections."""

    if not isinstance(query, str) or not query.strip():
        return {"error": "Policy query must be non-empty text."}

    if not isinstance(k, int) or k < 1:
        return {"error": "k must be a positive integer."}

    results = retrieve(query.strip(), k=k)

    return [
        {
            "policy_id": item["policy_id"],
            "score": float(item["rerank_score"]),
            "text": item["text"]
        }
        for item in results
    ]


# ---------- Direct testing ----------

if __name__ == "__main__":

    test_order = "ORD000266"

    print("\n========== ORDER DETAILS ==========")
    print(get_order_details(test_order))

    print("\n========== DELAY COMPENSATION ==========")
    print(check_delay_compensation(test_order))

    print("\n========== REFUND RISK ==========")
    print(predict_refund_risk(test_order))

    print("\n========== POLICY SEARCH ==========")
    print(search_policy("What compensation applies when delivery is 60 minutes late?"))
