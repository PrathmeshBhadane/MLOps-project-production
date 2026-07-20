import unittest
from fastapi.testclient import TestClient
from src.serving.app import app


class TestServingLayer(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_check_endpoint(self):
        """Test GET /health probe returns 200 OK and active model version."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertIn("active_model_version", data)

    def test_single_prediction_endpoint(self):
        """Test POST /predict real-time transaction inference."""
        payload = {
            "Time": 86400.0,
            "Amount": 250.0,
            "V1": -1.3598,
            "V2": -0.0727,
            "V3": 2.5363,
            "V4": 1.3781,
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("is_fraud", data)
        self.assertIn("fraud_probability", data)
        self.assertIn("model_version", data)
        self.assertEqual(data["status"], "success")

    def test_batch_prediction_endpoint(self):
        """Test POST /predict/batch endpoint."""
        payload = {
            "transactions": [
                {"Time": 100.0, "Amount": 50.0, "V1": 0.5},
                {"Time": 200.0, "Amount": 1200.0, "V1": -2.5},
            ]
        }
        response = self.client.post("/predict/batch", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["total_processed"], 2)
        self.assertEqual(len(data["predictions"]), 2)

    def test_invalid_payload_validation(self):
        """Test invalid request payload returns 422 Unprocessable Entity."""
        invalid_payload = {"Amount": "invalid_string_amount"}
        response = self.client.post("/predict", json=invalid_payload)
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
