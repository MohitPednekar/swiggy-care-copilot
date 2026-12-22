
from contextlib import asynccontextmanager
from typing import Optional
import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from src.predict import predict_one, load_model
from src.ticket_classifier import classify_ticket
from src.agent import run_agent
from src.memory import Memory


# Store active chat sessions in memory
sessions = {}

# Store model information after startup
model_info = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_info

    package = load_model("v2")

    model_info = {
        "version": "v2",
        "model_name": package["model_name"]
    }

    print("Swiggy Care Copilot API started successfully.")

    yield

    sessions.clear()


app = FastAPI(
    title="Swiggy Care Copilot API",
    description="API for refund-risk prediction, ticket classification and policy-based customer support.",
    version="1.0.0",
    lifespan=lifespan
)


# ---------- REQUEST MODELS ----------

class OrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str

    order_hour: int
    items_count: int
    order_value_inr: float
    delivery_distance_km: float
    promised_eta_min: float
    actual_delivery_min: float
    restaurant_rating: float
    customer_age: float
    customer_tenure_days: float
    orders_last_90d: float
    avg_order_value_inr: float
    segment: int


class TicketInput(BaseModel):
    message: str = Field(min_length=1, max_length=5000)


class AskInput(BaseModel):
    message: str = Field(min_length=1, max_length=5000)
    session_id: Optional[str] = None


# ---------- HEALTH CHECK ----------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_version": model_info.get("version"),
        "model_name": model_info.get("model_name"),
        "active_sessions": len(sessions)
    }


# ---------- REFUND RISK PREDICTION ----------

@app.post("/predict-risk")
def predict_risk(request: OrderInput):

    order = request.model_dump()

    customer_id = order.pop("customer_id")

    try:
        result = predict_one(
            order,
            version="v2"
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    return {
        "customer_id": customer_id,
        **result
    }


# ---------- TICKET CLASSIFICATION ----------

@app.post("/triage")
def triage(request: TicketInput):

    try:
        result = classify_ticket(request.message)

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    return {
        "ticket": request.message,
        "category": result["category"],
        "confidence": result["confidence"]
    }


# ---------- CUSTOMER SUPPORT AGENT ----------

@app.post("/ask")
def ask(request: AskInput):

    session_id = request.session_id or str(uuid.uuid4())

    if session_id not in sessions:

        sessions[session_id] = {
            "session": {},
            "memory": Memory()
        }

    stored = sessions[session_id]

    try:
        result = run_agent(
            request.message,
            session=stored["session"],
            memory=stored["memory"]
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    return {
        "session_id": session_id,
        "answer": result["answer"],
        "trace": result["trace"],
        "memory_context": result.get("memory_context")
    }


# ---------- RUN SERVER ----------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=False
    )
