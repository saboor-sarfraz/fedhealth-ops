import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from api.main import app


class ApiObservabilityTests(unittest.TestCase):
    def test_metrics_and_drift_endpoints_expose_aggregate_state(self):
        metadata = {
            "status": "deployed",
            "threshold": 1.0,
            "model_version": 7,
            "score_reference": {
                "schema_version": 1,
                "bin_upper_bounds": [0.5, 1.0, 2.0],
                "expected_proportions": [0.8, 0.1, 0.08, 0.02],
            },
        }
        with (
            patch("api.main.load_inference_model", return_value=object()),
            patch("api.main.load_deployment_metadata", return_value=metadata),
            patch(
                "api.main.get_reconstruction_errors",
                return_value=np.array([3.0], dtype=np.float32),
            ),
            TestClient(app) as client,
        ):
            for _ in range(100):
                prediction_response = client.post(
                    "/predict",
                    json={"samples": [0.0] * 200},
                )
            metrics_response = client.get("/metrics")
            drift_response = client.get("/drift")

        self.assertEqual(prediction_response.status_code, 200)
        self.assertEqual(
            prediction_response.json()["prediction"],
            "anomalous",
        )
        self.assertEqual(metrics_response.status_code, 200)
        self.assertIn(
            'fedhealth_predictions_total{prediction="anomalous"} 100.0',
            metrics_response.text,
        )
        request_counts = [
            sample.value
            for family in text_string_to_metric_families(metrics_response.text)
            for sample in family.samples
            if sample.name == "fedhealth_http_requests_total"
            and sample.labels
            == {
                "endpoint": "/predict",
                "method": "POST",
                "status": "200",
            }
        ]
        self.assertEqual(request_counts, [100.0])
        self.assertEqual(drift_response.json()["sample_count"], 100)
        self.assertGreater(drift_response.json()["psi"], 0.2)
        self.assertTrue(drift_response.json()["drift_detected"])


if __name__ == "__main__":
    unittest.main()
