# Agent Tool Validation Report

## 1. Overview

This document records the validation of the tools implemented in `src/agent_tools.py`.

The tests cover order lookup, late-delivery compensation, invalid order handling, policy retrieval and refund-risk prediction.

## 2. Test Environment

- Operating system: Windows
- Language: Python
- ML model: Logistic Regression (v2)
- Policy retrieval: Hybrid semantic and keyword retrieval
- Compensation policy: P01

## 3. Test Results

| Test | Input | Expected Result | Actual Result |
|---|---|---|---|
| 1 | ORD000266 | 104-minute delay, ₹100 compensation | PASS |
| 2 | ORD000047 | 58-minute delay, ₹50 compensation | PASS |
| 3 | ORD000009 | 30-minute delay, ₹50 compensation | PASS |
| 4 | ORD000001 | 29-minute delay, ₹0 compensation | PASS |
| 5 | ORD000002 | 8-minute delay, ₹0 compensation | PASS |
| 6 | ORD999999 | Order not found | PASS |
| 7 | ORD00026 | Invalid order ID rejected | PASS |
| 8 | Card refund timeline query | Retrieve P02 | PASS |
| 9 | ORD000266 refund-risk prediction | Return probability and prediction | PASS |

## 4. Compensation Boundary Validation

Policy P01 provides:
- ₹50 wallet credit for delays of at least 30 minutes.
- ₹100 wallet credit for delays of at least 60 minutes.
- No delay compensation for delays below 30 minutes.

The test results confirm the compensation boundaries at 30 and 60 minutes.

## 5. Policy Retrieval Validation

Test query:

"How long do card refunds take?"

Top retrieved policy: P02 – Refund Timelines.

Retrieved policy information confirms:
- Wallet refunds: instant.
- UPI refunds: 2–3 business days.
- Card refunds: 5–7 business days.

The expected policy was ranked first with a retrieval score of approximately 0.6075.

## 6. Refund-Risk Prediction Validation

Test order: ORD000266

| Metric | Result |
|---|---|
| Model version | v2 |
| Model | Logistic Regression |
| Refund probability | 0.99746 |
| Decision threshold | 0.50 |
| Predicted class | 1 |

The model classified this order as high refund risk.

This output represents a model prediction and does not guarantee a refund.

## 7. Error Handling

The tests verified:
- Unknown order IDs return an order-not-found error.
- Malformed order IDs return an invalid-format error.
- Policy retrieval returns ranked matching policy sections.

The agent must use these error results to provide appropriate customer-facing responses rather than inventing order details.

## 8. Overall Result

**9/9 tool scenarios returned the expected results.**

The validation demonstrates that the agent tools can retrieve order information, apply compensation rules, retrieve relevant policies and generate refund-risk predictions for the tested scenarios.

## 9. Limitations

- Validation uses a small set of predefined test cases.
- Refund-risk probabilities are model estimates and require calibration assessment before operational use.
- Policy retrieval quality depends on the available policy documents and retrieval configuration.
- Production deployment would require additional security, monitoring and broader testing.