# Part E — Agentic Customer Support Workflow

## 1. Objective

The objective of Part E is to develop an agentic customer-support workflow that understands customer messages, selects suitable tools, retrieves relevant information, maintains conversational context, and generates responses grounded in order data and company policies.

## 2. Agent Architecture

The agent follows a structured workflow:

1. **Perceive:** Receives and interprets the customer's message.
2. **Reason:** Determines the appropriate action based on the message.
3. **Act:** Executes the selected tool or retrieves conversational memory.
4. **Observe:** Examines the result returned by the tool.
5. **Respond:** Generates a customer-facing response.
6. **Finalize:** Stores the interaction in conversational memory and returns the response and execution trace.

## 3. Available Agent Tools

| Tool | Purpose |
|---|---|
| `get_order_details` | Retrieves order information and delivery details. |
| `check_delay_compensation` | Checks delay-based compensation eligibility under policy P01. |
| `predict_refund_risk` | Predicts refund risk using the trained refund prediction model. |
| `search_policy` | Retrieves relevant company policies using the policy retrieval system. |

## 4. Conversational Memory

The agent uses the custom Memory module to maintain conversational context.

The memory system supports:

- Short-term conversation history.
- Storage of important facts such as customer name, city and order ID.
- Semantic retrieval of relevant previous conversation turns.
- Contextual follow-up questions using previously mentioned order IDs.

The memory system allows customers to ask follow-up questions without repeatedly providing the same order information.

## 5. Tool Selection and Execution

The agent identifies the intent of a customer message and selects an appropriate action.

Examples:

- A late-delivery complaint triggers order lookup and compensation evaluation.
- A refund timeline question triggers policy retrieval.
- A refund-risk request triggers the trained prediction model.
- A follow-up question can use the previously stored order ID.

The agent also handles invalid order ID formats and nonexistent orders.

## ## 6. Validation Results

The following nine scenarios were executed using `python -m src.test_agent_tools`.

| Test | Input / Scenario | Observed Result |
|---|---|---|
| 1 | ORD000266 | 104-minute delay; INR 100 compensation |
| 2 | ORD000047 | 58-minute delay; INR 50 compensation |
| 3 | ORD000009 | 30-minute delay; INR 50 compensation |
| 4 | ORD000001 | 29-minute delay; no compensation |
| 5 | ORD000002 | 8-minute delay; no compensation |
| 6 | ORD999999 | Order not found |
| 7 | Invalid order ID | Invalid format detected |
| 8 | Card refund timeline | Correct retrieval of policy P02 |
| 9 | Refund risk for ORD000266 | Model v2 returned probability 0.99746 |

All nine scenarios produced the expected outputs during manual execution. These are validation scenarios rather than automated assertion-based unit tests.

## 7. Conversational Workflow Validation

The agent was also tested with a sequence of customer messages:

**Customer:** My order ORD000266 was very late.

**Agent:** Your order was 104 minutes later than promised. Under policy P01, you are eligible for INR 100 in wallet credit. It is added automatically within 24 hours.

**Customer:** Will I get any compensation for it?

**Agent:** The agent reused the previously mentioned order ID and returned the same compensation result.

**Customer:** What is the refund timeline for UPI?

**Agent:** UPI refunds generally take 2 to 3 business days after the refund is approved.

Greeting detection and memory-based name retrieval were also tested.

## 8. Execution Trace

The agent returns an execution trace containing:

- Perception of the incoming message.
- Selected action and action input.
- Tool observation.
- Final customer-facing response.

This provides visibility into the agent's decision and tool-execution workflow.

## 9. Limitations

- The current implementation uses rule-based intent and action selection rather than a fully autonomous language-model planner.
- Memory is maintained within the running application and is not permanent across application restarts.
- Refund-risk predictions are model estimates and should not independently determine refund approval or rejection.
- Policy retrieval quality depends on the available policy documents and retrieval thresholds.
- The greeting and introduction classifier may not recognize every conversational variation.

## 10. Conclusion

Part E implements a tool-using customer-support agent with conversational memory, policy retrieval, order lookup, delay-compensation evaluation and refund-risk prediction.

The validation scenarios demonstrate that the agent can select relevant tools, use previous conversational context and produce responses based on available order data and policies.