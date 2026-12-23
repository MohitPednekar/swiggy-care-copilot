
from src.rag import answer


IN_SCOPE_TESTS = [
    ("My food delivery arrived 45 minutes late. Do I get compensation?", "P01"),
    ("How long does a UPI refund take?", "P02"),
    ("I received the wrong food item. What should I do?", "P03"),
    ("My food arrived cold. Can I get a refund?", "P04"),
    ("Money was deducted but my order was not confirmed.", "P05"),
    ("Can I pay cash for an order worth 2500 rupees?", "P06"),
    ("What happens if I cancel after the restaurant accepts?", "P07"),
    ("Can I combine two promo codes?", "P08"),
    ("How can I change my registered mobile number?", "P09"),
    ("The app keeps freezing. How do I fix it?", "P10"),
    ("What benefits do Gold members receive?", "P11"),
    ("My complaint has not been resolved for 48 hours.", "P12")
]

OUT_OF_SCOPE_TESTS = [
    "What is the capital of Australia?",
    "Can you recommend a laptop under 60000 rupees?",
    "Explain mutual funds and investment options."
]


def main():
    correct = 0
    total = len(IN_SCOPE_TESTS)

    print("\n========== IN-SCOPE RAG EVALUATION ==========")

    for query, expected_policy in IN_SCOPE_TESTS:
        result = answer(query)
        predicted_policy = result["policy_id"]
        passed = predicted_policy == expected_policy

        if passed:
            correct += 1

        print("\nQuestion:", query)
        print("Expected:", expected_policy)
        print("Predicted:", predicted_policy)
        print("Result:", "PASS" if passed else "FAIL")
        print("Answer:", result["answer"])

    print("\n========== OUT-OF-SCOPE EVALUATION ==========")

    refused = 0

    for query in OUT_OF_SCOPE_TESTS:
        result = answer(query)
        passed = (
            result["answer"] == "No policy found for this question."
        )

        if passed:
            refused += 1

        print("\nQuestion:", query)
        print("Answer:", result["answer"])
        print("Result:", "PASS" if passed else "FAIL")

    print("\n========== FINAL RAG METRICS ==========")
    print(
        f"In-scope policy accuracy: "
        f"{correct}/{total} = {correct / total:.2%}"
    )
    print(
        f"Out-of-scope refusal rate: "
        f"{refused}/{len(OUT_OF_SCOPE_TESTS)} = "
        f"{refused / len(OUT_OF_SCOPE_TESTS):.2%}"
    )


if __name__ == "__main__":
    main()
