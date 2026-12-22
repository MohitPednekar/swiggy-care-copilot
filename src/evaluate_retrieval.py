
from policy_retrieval import create_store, retrieve


EXPECTED = {
    "My food delivery arrived 45 minutes late. Do I get compensation?": "P01",
    "How long does a UPI refund take?": "P02",
    "I received the wrong food item. What should I do?": "P03",
    "My food arrived cold. Can I get a refund?": "P04",
    "Money was deducted but my order was not confirmed.": "P05",
    "Can I pay cash for an order worth 2500 rupees?": "P06",
    "What happens if I cancel after the restaurant accepts?": "P07",
    "Can I combine two promo codes?": "P08",
    "How can I change my registered mobile number?": "P09",
    "The app keeps freezing. How do I fix it?": "P10",
    "What benefits do Gold members receive?": "P11",
    "My complaint has not been resolved for 48 hours.": "P12"
}


def main():

    store = create_store()

    hit_at_1 = 0
    hit_at_3 = 0

    print("\n========== RETRIEVAL EVALUATION ==========")

    for query, expected_policy in EXPECTED.items():

        results = retrieve(
            query=query,
            k=3,
            store=store
        )

        retrieved_policies = [
            result["policy_id"] for result in results
        ]

        top1 = retrieved_policies[0]

        if top1 == expected_policy:
            hit_at_1 += 1

        if expected_policy in retrieved_policies:
            hit_at_3 += 1

        print("\nQuery:", query)
        print("Expected:", expected_policy)
        print("Retrieved:", retrieved_policies)
        print("Top-1:", "PASS" if top1 == expected_policy else "MISS")
        print(
            "Top-3:",
            "PASS" if expected_policy in retrieved_policies else "MISS"
        )

    total = len(EXPECTED)

    print("\n========== FINAL METRICS ==========")
    print(f"Hit@1: {hit_at_1}/{total} = {hit_at_1 / total:.2%}")
    print(f"Hit@3: {hit_at_3}/{total} = {hit_at_3 / total:.2%}")


if __name__ == "__main__":
    main()
