
import unittest
import pandas as pd

from fastapi.testclient import TestClient
from app import app


class TestSwiggyCareAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()

        # Load a real order for the prediction test
        df = pd.read_csv("data/processed/orders_model.csv")
        order = df[df["order_id"] == "ORD000266"].iloc[0]

        cls.order_payload = {
            "customer_id": str(order["customer_id"]),
            "order_hour": int(order["order_hour"]),
            "items_count": int(order["items_count"]),
            "order_value_inr": float(order["order_value_inr"]),
            "delivery_distance_km": float(order["delivery_distance_km"]),
            "promised_eta_min": float(order["promised_eta_min"]),
            "actual_delivery_min": float(order["actual_delivery_min"]),
            "restaurant_rating": float(order["restaurant_rating"]),
            "customer_age": float(order["customer_age"]),
            "customer_tenure_days": float(order["customer_tenure_days"]),
            "orders_last_90d": float(order["orders_last_90d"]),
            "avg_order_value_inr": float(order["avg_order_value_inr"]),
            "segment": int(order["segment"])
        }

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)

    def test_health(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "healthy")

    def test_refund_prediction(self):
        response = self.client.post(
            "/predict-risk",
            json=self.order_payload
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("refund_probability", response.json())
        self.assertIn("refund_risk_prediction", response.json())

    def test_invalid_prediction(self):
        response = self.client.post(
            "/predict-risk",
            json={"customer_id": "C0861"}
        )

        self.assertEqual(response.status_code, 422)

    def test_ticket_classification(self):
        response = self.client.post(
            "/triage",
            json={
                "message": "My food arrived very late and was completely cold."
            }
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("category", response.json())
        self.assertIn("confidence", response.json())

    def test_empty_ticket(self):
        response = self.client.post(
            "/triage",
            json={"message": ""}
        )

        self.assertEqual(response.status_code, 422)

    def test_agent_and_memory(self):
        session_id = "automated-test-session"

        first = self.client.post(
            "/ask",
            json={
                "message": "My order ORD000266 was very late.",
                "session_id": session_id
            }
        )

        self.assertEqual(first.status_code, 200)
        self.assertIn("INR 100", first.json()["answer"])

        second = self.client.post(
            "/ask",
            json={
                "message": "Will I get compensation for it?",
                "session_id": session_id
            }
        )

        self.assertEqual(second.status_code, 200)
        self.assertIn("INR 100", second.json()["answer"])
        self.assertEqual(
            second.json()["session_id"],
            session_id
        )

    def test_empty_agent_message(self):
        response = self.client.post(
            "/ask",
            json={"message": ""}
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main(verbosity=2)
