# Agent Design and Architecture

## 1. Overview

The Swiggy Care Copilot uses a single-agent architecture to handle customer support queries. The agent interprets customer messages, selects appropriate tools, executes actions, observes their results and generates a response.

The implementation follows the **Perceive–Reason–Act–Observe** cycle.

## 2. Agent Workflow

1. **Perceive:** Receives and validates the customer's message. Extracts relevant order IDs and retrieves conversation memory.
2. **Reason:** Identifies the customer's intent, such as delay compensation, refund-risk prediction, order details or policy questions.
3. **Act:** Selects and executes the appropriate tool.
4. **Observe:** Examines the tool output, including successful results and errors.
5. **Respond:** Generates a customer-facing answer using the observed information and relevant policy.

## 3. Available Agent Tools

| Tool | Responsibility |
|---|---|
| `get_order_details` | Retrieves order information using an order ID. |
| `check_delay_compensation` | Calculates eligible delay compensation under policy P01. |
| `predict_refund_risk` | Predicts refund risk using the trained Logistic Regression model. |
| `search_policy` | Retrieves relevant customer-support policies using hybrid retrieval. |

## 4. Tool Selection

The agent uses message keywords, order IDs, conversation context and saved memory to select an action.

Examples:

- A delayed-order complaint triggers delay compensation checking.
- A refund-risk question triggers the trained prediction model.
- A question about card refunds triggers policy retrieval for P02.
- A follow-up question can reuse the previously discussed order ID.
- An unknown order returns an appropriate error instead of inventing order information.

## 5. Execution Trace

Each agent execution records the following information:

- Thought: Identified customer intent and reasoning.
- Action: Selected tool or operation.
- Action input: Arguments passed to the selected tool.
- Observation: Result returned by the operation.

This trace helps inspect the agent's decisions and debug incorrect responses.

## 6. Single-Agent vs Multi-Agent Architecture

### Single-Agent Architecture

The current implementation uses one central agent to interpret customer requests and select the appropriate tools.

Advantages:
- Simple architecture.
- Lower implementation complexity.
- Shared conversation memory.
- Easier debugging and evaluation.

### Multi-Agent Architecture

A possible multi-agent extension could divide responsibilities among specialized agents:

- Ticket Classification Agent: Identifies the support category.
- Refund Risk Agent: Predicts refund risk.
- Policy Agent: Retrieves relevant policies.
- Customer Support Agent: Coordinates results and generates the final response.

Specialized agents could work independently and pass their outputs to a coordinating agent. However, this increases orchestration complexity and execution overhead.

## 7. Current Implementation and Limitations

The project implements a single-agent system with multiple tools rather than independently running autonomous agents.

Intent selection is primarily rule-based. The response generation uses deterministic templates and retrieved policy information rather than a paid external LLM API.

The system is a prototype and requires further testing with larger, more diverse customer conversations before production deployment.