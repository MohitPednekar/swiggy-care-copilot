
import re

from src.agent_tools import (
    get_order_details,
    check_delay_compensation,
    predict_refund_risk,
    search_policy
)
from src.memory import Memory


def run_agent(message, session=None, memory=None):
    """Run the customer-support agent with conversation memory."""

    if session is None:
        session = {}

    if memory is None:
        memory = Memory()

    trace = []

    # ---------- PERCEIVE ----------

    if not isinstance(message, str) or not message.strip():
        return {
            "answer": "Please enter a valid message.",
            "trace": trace,
            "session": session
        }

    message = message.strip()
    lower = message.lower()

    memory.add_turn("user", message)

    trace.append({
        "step": "Perceive",
        "thought": "Understand the customer's message and retrieve relevant context.",
        "observation": message
    })

    context = memory.build_context(message)

    # Extract valid or malformed order references.
    order_match = re.search(r"\bORD\d+\b", message.upper())
    order_id = order_match.group(0) if order_match else None

    if order_id and not re.fullmatch(r"ORD\d{6}", order_id):
        answer = (
            "That order ID has an invalid format. "
            "Please provide an ID like ORD000266."
        )

        trace.append({
            "step": "Reason",
            "thought": "The order ID is malformed. Do not call any tools.",
            "action": "none",
            "action_input": {"order_id": order_id}
        })

        trace.append({
            "step": "Respond",
            "thought": "Explain the input validation issue.",
            "observation": answer
        })

        memory.add_turn("assistant", answer)

        return {
            "answer": answer,
            "trace": trace,
            "session": session,
            "memory_context": context
        }

    if order_id:
        session["last_order_id"] = order_id

    active_order_id = (
        order_id
        or session.get("last_order_id")
        or memory.get("last_order_id")
    )

    # ---------- GREETING ----------

    greetings = (
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening"
    )

    normalized_message = re.sub(
        r"[^\w\s]", "", lower
    ).strip()

    if (
        normalized_message in greetings
        or (
            any(
                normalized_message.startswith(g + " ")
                for g in greetings
            )
            and len(normalized_message.split()) <= 5
        )
    ):
        answer = (
            "Hello! Welcome to Swiggy Care. "
            "How can I help you with your order today?"
        )

        trace.append({
            "step": "Respond",
            "thought": "Recognize a greeting without calling an unrelated tool.",
            "observation": answer
        })

        memory.add_turn("assistant", answer)

        return {
            "answer": answer,
            "trace": trace,
            "session": session,
            "memory_context": context
        }

    # ---------- REASON ----------

    memory_question = any(phrase in lower for phrase in [
        "what is my name",
        "which order did i complain",
        "remind me which order",
        "what did i ask earlier",
        "changing my number",
        "change my number"
    ])

    if memory_question:
        action = "memory_recall"

    elif any(word in lower for word in [
        "compensation",
        "compensate",
        "wallet credit",
        "late",
        "delay"
    ]):
        action = "check_delay_compensation"

    elif any(word in lower for word in [
        "refund risk",
        "risk prediction",
        "risk score"
    ]):
        action = "predict_refund_risk"

    elif any(word in lower for word in [
        "order status",
        "order details",
        "my order"
    ]):
        action = "get_order_details"

    else:
        action = "search_policy"

    action_input = (
        {"query": message}
        if action in ("memory_recall", "search_policy")
        else {"order_id": active_order_id}
    )

    trace.append({
        "step": "Reason",
        "thought": f"Choose the appropriate action: {action}.",
        "action": action,
        "action_input": action_input
    })

    # ---------- ACT ----------

    observation = None

    if action == "memory_recall":
        observation = context["recalled_turns"]

    elif action == "search_policy":
        observation = search_policy(message)

    elif not active_order_id:
        observation = {
            "error": "Please provide your order ID so I can check it."
        }

    elif action == "get_order_details":
        observation = get_order_details(active_order_id)

    elif action == "check_delay_compensation":
        details = get_order_details(active_order_id)

        if "error" in details:
            observation = details
        else:
            delay = details["delay_minutes"]

            amount = (
                100 if delay >= 60
                else 50 if delay >= 30
                else 0
            )

            observation = {
                "order_id": active_order_id,
                "delay_minutes": delay,
                "compensation_inr": amount,
                "policy_id": "P01"
            }

    elif action == "predict_refund_risk":
        observation = predict_refund_risk(active_order_id)

    # ---------- OBSERVE ----------

    trace.append({
        "step": "Observe",
        "thought": "Evaluate the action result before answering.",
        "observation": observation
    })

    # ---------- RESPOND ----------

    if isinstance(observation, dict) and "error" in observation:
        answer = observation["error"]

    elif action == "memory_recall":
        facts = memory.key_facts

        name = facts.get("name", "not provided")
        previous_order = facts.get("last_order_id", "not found")

        if "name" in lower and (
            "order" in lower or "complain" in lower
        ):
            answer = (
                f"Your name is {name}, and the order you complained "
                f"about was {previous_order}."
            )

        elif "name" in lower:
            answer = f"Your name is {name}."

        elif "order" in lower or "complain" in lower:
            answer = f"The order you mentioned was {previous_order}."

        elif observation:
            best = observation[0]
            answer = (
                f"Earlier, in conversation turn {best['turn']}, "
                f"you asked: \"{best['text']}\"."
            )

        else:
            answer = (
                "I couldn't find that detail in our earlier conversation."
            )

    elif action == "check_delay_compensation":
        amount = observation["compensation_inr"]
        delay = observation["delay_minutes"]

        if amount:
            answer = (
                f"Your order was {delay} minutes later than promised. "
                f"Under policy P01, you are eligible for INR {amount} "
                "in wallet credit. It is added automatically within 24 hours."
            )
        else:
            answer = (
                f"Your order was {delay} minutes later than promised. "
                "It does not qualify for delay compensation under P01."
            )

    elif action == "get_order_details":
        answer = (
            f"I found order {observation['order_id']}. "
            f"It was placed in {observation['city']} with "
            f"{observation['membership_level']} membership. "
            f"The delivery delay was {observation['delay_minutes']} minutes."
        )

    elif action == "predict_refund_risk":
        probability = observation["refund_probability"] * 100
        prediction = observation["refund_risk_prediction"]

        answer = (
            f"The model estimates a {probability:.2f}% refund risk "
            f"for order {active_order_id}. "
            f"Risk classification: {'High' if prediction else 'Low'}. "
            "This is a prediction, not a refund approval decision."
        )

    else:
        if not observation:
            answer = "No relevant policy was found for your question."

        else:
            best = observation[0]
            policy_id = best["policy_id"]

            if policy_id == "P02":
                if "upi" in lower:
                    answer = (
                        "UPI refunds generally take 2 to 3 business days "
                        "after the refund is approved."
                    )

                elif "card" in lower:
                    answer = (
                        "Card refunds generally take 5 to 7 business days "
                        "after the refund is approved."
                    )

                elif "wallet" in lower:
                    answer = (
                        "Wallet refunds are processed instantly after approval."
                    )

                else:
                    answer = (
                        "Approved refunds are returned to the original "
                        "payment method. The processing time depends on "
                        "the payment method."
                    )

            else:
                policy_text = re.sub(
                    r"^## P\d+ - [^\n]*\n?",
                    "",
                    best["text"]
                ).strip()

                answer = (
                    f"According to policy {policy_id}: {policy_text}"
                )

    # ---------- FINALIZE ----------

    trace.append({
        "step": "Respond",
        "thought": "Respond using the retrieved facts or tool result.",
        "observation": answer
    })

    memory.add_turn("assistant", answer)

    return {
        "answer": answer,
        "trace": trace,
        "session": session,
        "memory_context": context
    }


# ---------- MAIN TEST ----------

if __name__ == "__main__":

    session = {}
    memory = Memory()

    test_messages = [
        "Hi, how are you?",
        "My order ORD000266 was very late.",
        "Will I get any compensation for it?",
        "What is the refund timeline for UPI?",
        "What is my name?"
    ]

    for message in test_messages:
        print("\n" + "=" * 60)
        print("CUSTOMER:", message)

        result = run_agent(message, session, memory)

        print("AGENT:", result["answer"])
        print("TRACE:")

        for step in result["trace"]:
            print(step)
