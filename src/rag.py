
import re
from pathlib import Path

from src.policy_retrieval import retrieve, load_store


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_FILE = PROJECT_ROOT / "prompts" / "system_prompt.md"

# Initial hybrid confidence threshold.
MIN_SCORE = 0.30

# If the top two policies are this close, treat the
# result as ambiguous.
MIN_SCORE_GAP = 0.02


# =====================================================
# LOAD SYSTEM PROMPT
# =====================================================

def load_system_prompt():

    if not PROMPT_FILE.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {PROMPT_FILE}"
        )

    return PROMPT_FILE.read_text(encoding="utf-8")


# =====================================================
# DETERMINISTIC ANSWER GENERATOR
# =====================================================

def mock_llm(query, context, system_prompt):

    """
    Deterministic answer generator.

    Uses the highest-ranked policy context.
    """

    if not context:
        return "No policy found for this question."

    policy = context[0]
    policy_id = policy["policy_id"]

    # P01: Late delivery
    if policy_id == "P01":
        return (
            "Orders arriving at least 30 minutes after the promised ETA "
            "receive ₹50 wallet credit. Delays of at least 60 minutes "
            "receive ₹100 wallet credit. [P01]"
        )

    # P02: Refund timelines
    if policy_id == "P02":
        return (
            "Approved UPI refunds take 2–3 business days. "
            "Wallet refunds are instant, while card refunds take "
            "5–7 business days. The timeline starts after approval. [P02]"
        )

    # P03: Missing or wrong items
    if policy_id == "P03":
        return (
            "Report a missing or incorrect item within 2 hours of delivery. "
            "Care can refund the affected item or arrange a replacement. "
            "[P03]"
        )

    # P04: Food quality
    if policy_id == "P04":
        return (
            "Report cold, stale, spilled or unhygienic food within 1 hour. "
            "Verified complaints may receive a refund of up to 100% "
            "of the affected item's value. [P04]"
        )

    # P05: Failed payment
    if policy_id == "P05":
        return (
            "If money was deducted but the order was not confirmed, "
            "the amount is automatically reversed within 48 hours. "
            "If it is not reversed, contact care with your transaction "
            "reference. [P05]"
        )

    # P06: Cash on Delivery
    if policy_id == "P06":
        return (
            "Cash on Delivery is available only for orders up to ₹2,000. "
            "Orders above ₹2,000 must be paid online. [P06]"
        )

    # P07: Cancellation
    if policy_id == "P07":
        return (
            "Cancellation is free within 60 seconds of placing an order. "
            "After restaurant acceptance, the cancellation fee is "
            "50% of the order value. [P07]"
        )

    # P08: Promo codes
    if policy_id == "P08":
        return (
            "Only one promo code can be applied to an order. "
            "Promo codes cannot be combined with wallet cashback. [P08]"
        )

    # P09: Mobile number
    if policy_id == "P09":
        return (
            "You can change your registered mobile number in account "
            "settings after verifying the OTP sent to your existing number. "
            "[P09]"
        )

    # P10: App problems
    if policy_id == "P10":
        return (
            "Update the app to the latest version and clear its cache. "
            "If the problem continues, customer care can log a technical "
            "ticket and share its reference number. [P10]"
        )

    # P11: Gold membership
    if policy_id == "P11":
        return (
            "Gold members receive free delivery on orders above ₹199 "
            "and priority handling of care tickets. [P11]"
        )

    # P12: Escalation
    if policy_id == "P12":
        return (
            "A complaint unresolved for 48 hours is escalated to a senior "
            "care executive, who must respond within 24 hours. [P12]"
        )

    return "No policy found for this question."


# =====================================================
# RAG ANSWER FUNCTION
# =====================================================


def answer(query):

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Query must be a non-empty string."
        )

    store = load_store()

    results = retrieve(
        query=query,
        k=3,
        store=store
    )

    refusal = "No policy found for this question."

    # No policies retrieved.
    if not results:

        return {
            "query": query,
            "answer": refusal,
            "policy_id": None,
            "retrieved_policies": results,
            "status": "no_match"
        }

    # Use the intent-aware ranking score.
    top_score = results[0]["rerank_score"]

    # Check minimum confidence.
    if top_score < MIN_SCORE:

        return {
            "query": query,
            "answer": refusal,
            "policy_id": None,
            "retrieved_policies": results,
            "status": "low_confidence"
        }

    # Check ambiguity between the top two policies.
    if len(results) > 1:

        second_score = results[1]["rerank_score"]

        score_gap = top_score - second_score

        if score_gap < MIN_SCORE_GAP:

            return {
                "query": query,
                "answer": refusal,
                "policy_id": None,
                "retrieved_policies": results,
                "status": "ambiguous"
            }

    # Use the highest-ranked policy.
    context = [results[0]]

    system_prompt = load_system_prompt()

    response = mock_llm(
        query=query,
        context=context,
        system_prompt=system_prompt
    )

    policy_match = re.search(
        r"\[(P\d{2})\]",
        response
    )

    return {
        "query": query,
        "answer": response,
        "policy_id": (
            policy_match.group(1)
            if policy_match else None
        ),
        "retrieved_policies": results,
        "status": "answered"
    }


if __name__ == "__main__":

    test_queries = [
        "How long does a UPI refund take?",
        "Can I pay cash for an order worth 2500 rupees?",
        "What benefits do Gold members receive?",
        "How can I change my registered mobile number?",
        "Who won the cricket world cup?"
    ]

    print("\n========== RAG ANSWER TEST ==========")

    for query in test_queries:

        result = answer(query)

        print("\nQuestion:", query)
        print("Answer:", result["answer"])
        print("Policy:", result["policy_id"])
        print("Status:", result["status"])

        print(
            "Retrieved:",
            [
                (
                    item["policy_id"],
                    round(item["combined_score"], 4)
                )
                for item in result["retrieved_policies"]
            ]
        )


