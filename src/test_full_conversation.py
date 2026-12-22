
from src.agent import run_agent
from src.memory import Memory


messages = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?"
]


def main():
    session = {}
    memory = Memory()
    results = []

    print("\n========== 12-TURN CUSTOMER CONVERSATION ==========")

    for number, message in enumerate(messages, start=1):

        result = run_agent(
            message,
            session=session,
            memory=memory
        )

        results.append(result)

        print(f"\nTURN {number}")
        print("CUSTOMER:", message)
        print("AGENT:", result["answer"])

        if number in (3, 11, 12):
            print("MEMORY CONTEXT:")
            print(result.get("memory_context"))

    print("\n========== FINAL MEMORY FACTS ==========")
    print(memory.key_facts)

    print("\n========== VALIDATION ==========")

    checks = {
        "Turn 3: ₹100 compensation":
            "₹100" in results[2]["answer"],

        "Turn 11: remembers Aarav":
            "Aarav" in results[10]["answer"],

        "Turn 11: remembers order":
            "ORD000266" in results[10]["answer"],

        "Turn 12: recalls mobile-number question":
            (
                "registered mobile number"
                in results[11]["answer"].lower()
                or "mobile number"
                in results[11]["answer"].lower()
            ),

        "Name saved in key facts":
            memory.get("name") == "Aarav",

        "City saved in key facts":
            memory.get("city") == "Pune",

        "Order saved in key facts":
            memory.get("last_order_id") == "ORD000266"
    }

    for label, passed in checks.items():
        print(
            f"{'PASS' if passed else 'FAIL'}: {label}"
        )

    passed_count = sum(checks.values())

    print(
        f"\nOverall: {passed_count}/{len(checks)} checks passed."
    )


if __name__ == "__main__":
    main()
