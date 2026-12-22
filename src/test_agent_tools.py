
from src.agent_tools import (
    get_order_details,
    check_delay_compensation,
    predict_refund_risk,
    search_policy
)


def main():

    print("\n========== PART E TOOL VALIDATION ==========")

    # 1. Order delayed by 104 minutes
    print("\nTEST 1: ORD000266")
    print(check_delay_compensation("ORD000266"))

    # 2. Order delayed by 58 minutes
    print("\nTEST 2: ORD000047")
    print(check_delay_compensation("ORD000047"))

    # 3. Order delayed by 30 minutes
    print("\nTEST 3: ORD000009")
    print(check_delay_compensation("ORD000009"))

    # 4. Order delayed by 29 minutes
    print("\nTEST 4: ORD000001")
    print(check_delay_compensation("ORD000001"))

    # 5. Order delayed by 8 minutes
    print("\nTEST 5: ORD000002")
    print(check_delay_compensation("ORD000002"))

    # 6. Unknown order
    print("\nTEST 6: ORD999999")
    print(get_order_details("ORD999999"))

    # 7. Invalid order ID
    print("\nTEST 7: Invalid order ID")
    try:
        print(get_order_details("ORD00026"))
    except ValueError as error:
        print("Correctly rejected:", error)

    # 8. Policy retrieval
    print("\nTEST 8: Card refund timeline")
    print(search_policy("How long do card refunds take?"))

    # 9. Refund risk prediction
    print("\nTEST 9: Refund risk")
    print(predict_refund_risk("ORD000266"))


if __name__ == "__main__":
    main()
