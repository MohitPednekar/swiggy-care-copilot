# API Validation Log

## 1. Overview

The Swiggy Care Copilot exposes four REST API endpoints using FastAPI.

Base URL: `http://127.0.0.1:8000`

Interactive documentation: `/docs`

## 2. Health Check

**Request**

```http
GET /health
```

**Response — HTTP 200**

```json
{
  "status": "healthy",
  "model_version": "v2",
  "model_name": "Logistic Regression",
  "active_sessions": 0
}
```

**Result:** Passed.

## 3. Refund-Risk Prediction

**Request**

```http
POST /predict-risk
```

Input: Customer C0861 and 12 model features.

**Response — HTTP 200**

```json
{
  "customer_id": "C0861",
  "model_version": "v2",
  "model_name": "Logistic Regression",
  "refund_probability": 0.9974626782558143,
  "risk_threshold": 0.5,
  "refund_risk_prediction": 1
}
```

**Result:** Passed.

## 4. Ticket Classification

**Request**

```http
POST /triage
```

Input: "My food arrived very late and was completely cold."

**Response — HTTP 200**

```json
{
  "ticket": "My food arrived very late and was completely cold.",
  "category": "food_quality",
  "confidence": 0.996
}
```

**Result:** Passed.

## 5. Customer Support Agent

**Request**

```http
POST /ask
```

Input: "My order ORD000266 was very late."

**Response — HTTP 200**

The agent identified a 104-minute delay and returned ₹100 wallet credit eligibility under policy P01.

The execution trace demonstrated:

- Perceive
- Reason
- Act
- Observe
- Respond

**Result:** Passed.

## 6. Conversational Memory

A follow-up request used the same session ID:

"Will I get any compensation for it?"

The agent recalled order ORD000266 and returned the same ₹100 compensation information.

**Result:** Passed.

## 7. Automated API Validation

Automated tests were executed using:

```powershell
python -m unittest tests.test_api -v
```

| Test | Result |
|---|---|
| Health check | PASS |
| Refund-risk prediction | PASS |
| Invalid prediction input | PASS |
| Ticket classification | PASS |
| Empty ticket validation | PASS |
| Agent and memory | PASS |
| Empty agent message validation | PASS |

Total tests: 7

Passed: 7

Failed: 0

Execution time: 1.888 seconds.

## 8. Performance Benchmark

Refer to `performance_benchmark.md` for the individual and batch prediction measurements.

## 9. Limitations

- API was tested locally, not deployed publicly.
- Chat sessions are stored in application memory and are not persistent.
- The system uses a deterministic mock LLM rather than a paid external language model.
- API response times depend on local hardware and system load.