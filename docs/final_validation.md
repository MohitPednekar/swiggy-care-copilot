# Final Project Validation Report

## 1. Overview

This document records the final validation performed on the Swiggy Care Copilot project on 23 December 2026.

## 2. API Testing

Automated tests were executed using:

```powershell
python -m unittest tests.test_api -v
```

**Result:** 7/7 tests passed.

Validated:
- Health endpoint.
- Refund-risk prediction.
- Invalid prediction input.
- Ticket classification.
- Empty ticket validation.
- Agent response and conversational memory.
- Empty agent message validation.

## 3. Agent Tool Validation

Executed:

```powershell
python -m src.test_agent_tools
```

Validated:
- Delivery delay compensation calculations.
- 30-minute, 58-minute and 104-minute delay cases.
- No compensation for delays below 30 minutes.
- Unknown order handling.
- Invalid order ID handling.
- Refund policy retrieval.
- Refund-risk prediction.

All nine test scenarios produced the expected results.

## 4. Conversational Memory Validation

Executed:

```powershell
python -m src.test_full_conversation
```

**Result:** 7/7 validation checks passed.

Validated:
- Name extraction and recall.
- City extraction and recall.
- Order ID memory.
- Compensation follow-up using conversation context.
- Retrieval of an earlier mobile-number question.

## 5. RAG Evaluation

Executed:

```powershell
python src/evaluate_rag.py
```

| Evaluation | Result |
|---|---:|
| In-scope policy questions | 12/12 |
| Out-of-scope refusal | 3/3 |
| In-scope accuracy | 100% |
| Out-of-scope refusal rate | 100% |

These results apply only to the small evaluation dataset used in this project.

## 6. Dependency Validation

Executed:

```powershell
python -m pip check
```

Result:

`No broken requirements found.`

The requirements file was also converted to UTF-8 encoding.

## 7. Known Limitations

- The project uses synthetic order and customer data.
- The RAG response generator uses deterministic mock responses rather than a live LLM.
- The greeting message can be incorrectly routed to a policy response.
- Conversational sessions use in-memory storage.
- Evaluation datasets are limited in size.
- Production deployment, continuous monitoring and real-world model validation remain future work.

## 8. Final Assessment

The core components of Swiggy Care Copilot were successfully executed and validated in the local development environment.

The project demonstrates data analysis, machine learning, NLP, semantic retrieval, agent tool use, conversational memory, API development, testing and responsible AI documentation.

This is an educational prototype and is not a production Swiggy customer-support system.