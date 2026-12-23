# API Validation Log

## 1. Overview

The Swiggy Care Copilot exposes four REST API endpoints using FastAPI.

- **Base URL:** `http://127.0.0.1:8000`
- **Interactive API documentation:** `http://127.0.0.1:8000/docs`
- **Framework:** FastAPI

## 2. Health Check

### Request

```http
GET /health
```

### Response — HTTP 200

```json
{
  "status": "healthy",
  "model_version": "v2",
  "model_name": "Logistic Regression",
  "active_sessions": 0
}
```

**Result:** PASS

## 3. Refund-Risk Prediction

### Example 1: Valid Prediction

**Request**

```http
POST /predict-risk
Content-Type: application/json
```

Input: Customer C0861 with all 12 required model features.

### Response — HTTP 200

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

**Result:** PASS

### Example 2: Invalid Prediction Input

**Request**

```http
POST /predict-risk
Content-Type: application/json
```

```json
{
  "customer_id": "C0861"
}
```

### Expected Response — HTTP 422

The API rejects the request because the required model features are missing.

**Result:** PASS

## 4. Ticket Classification

### Example 1: Valid Ticket

**Request**

```http
POST /triage
Content-Type: application/json
```

```json
{
  "message": "My food arrived very late and was completely cold."
}
```

### Response — HTTP 200

```json
{
  "ticket": "My food arrived very late and was completely cold.",
  "category": "food_quality",
  "confidence": 0.996
}
```

**Result:** PASS

### Example 2: Empty Ticket

**Request**

```http
POST /triage
Content-Type: application/json
```

```json
{
  "message": ""
}
```

### Expected Response — HTTP 422

The API rejects an empty ticket message.

**Result:** PASS

## 5. Customer Support Agent

### Example 1: Order Compensation Query

**Request**

```http
POST /ask
Content-Type: application/json
```

```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "automated-test-session"
}
```

### Observed Response — HTTP 200

The agent identified a 104-minute delay and returned INR 100 wallet credit eligibility under policy P01.

**Result:** PASS

### Example 2: Follow-up Query

**Request**

```json
{
  "message": "Will I get compensation for it?",
  "session_id": "automated-test-session"
}
```

### Observed Response — HTTP 200

The agent recalled the previously mentioned order ORD000266 and returned the same INR 100 compensation information.

**Result:** PASS

### Example 3: Empty Agent Message

**Request**

```json
{
  "message": ""
}
```

### Expected Response — HTTP 422

The API rejects an empty customer message.

**Result:** PASS

## 6. Agent Execution Trace

The agent response includes an execution trace demonstrating:

1. Perceive
2. Reason
3. Act
4. Observe
5. Respond

The trace provides visibility into tool selection, action inputs, tool observations and final responses.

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

- Total tests: 7
- Passed: 7
- Failed: 0
- Latest recorded execution time: 1.777 seconds

**Overall result: PASS**

## 8. Performance Benchmark

Refer to `performance_benchmark.md` for individual and batch prediction measurements.

## 9. Limitations

- The API was tested locally and was not deployed publicly.
- Chat sessions are stored in application memory and are not persistent across application restarts.
- The system uses a deterministic mock LLM rather than an externally hosted generative language model.
- API response times depend on local hardware and system load.
- Refund-risk predictions are estimates and should not independently determine refund approval or rejection.