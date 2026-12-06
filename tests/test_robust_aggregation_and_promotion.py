import unittest

import numpy as np

from hospital_clients.aggregation import (
    coordinatewise_median,
    diagnose_client_updates,
    krum_select_update,
    poison_model_update,
)
from model_promotion import evaluate_promotion


class RobustAggregationTests(unittest.TestCase):
    def test_coordinatewise_median_rejects_one_extreme_client_update(self):
        result = coordinatewise_median(
            [
                [np.array([1.0, 3.0], dtype=np.float32)],
                [np.array([2.0, 4.0], dtype=np.float32)],
                [np.array([1000.0, -1000.0], dtype=np.float32)],
            ]
        )

        np.testing.assert_array_equal(result[0], np.array([2.0, 3.0]))

    def test_poisoned_update_sign_flips_and_amplifies_local_delta(self):
        result = poison_model_update(
            [np.array([2.0, 4.0], dtype=np.float32)],
            [np.array([3.0, 2.0], dtype=np.float32)],
            strength=5.0,
        )

        np.testing.assert_array_equal(result[0], np.array([-3.0, 14.0]))

    def test_median_rejects_too_few_clients(self):
        with self.assertRaises(ValueError):
            coordinatewise_median([[np.array([1.0])], [np.array([2.0])]])

    def test_krum_selects_central_update_and_rejects_unsupported_fault_budget(self):
        selected, parameters, scores = krum_select_update(
            [
                [np.array([0.0], dtype=np.float32)],
                [np.array([1.0], dtype=np.float32)],
                [np.array([100.0], dtype=np.float32)],
            ]
        )

        self.assertEqual(selected, 0)
        np.testing.assert_array_equal(parameters[0], np.array([0.0]))
        self.assertGreater(scores[2], scores[0])
        with self.assertRaisesRegex(ValueError, "at least 2"):
            krum_select_update(
                [[np.array([0.0])], [np.array([1.0])], [np.array([2.0])]],
                num_malicious_clients=1,
            )

    def test_update_diagnostics_flag_extreme_client_delta(self):
        diagnostics = diagnose_client_updates(
            ["A", "B", "C"],
            [np.array([0.0], dtype=np.float32)],
            [
                [np.array([1.0], dtype=np.float32)],
                [np.array([1.1], dtype=np.float32)],
                [np.array([100.0], dtype=np.float32)],
            ],
        )

        self.assertFalse(diagnostics[0]["suspected_outlier"])
        self.assertFalse(diagnostics[1]["suspected_outlier"])
        self.assertTrue(diagnostics[2]["suspected_outlier"])


class PromotionGateTests(unittest.TestCase):
    def test_candidate_must_pass_floor_and_improve_existing_federated_model(self):
        self.assertFalse(evaluate_promotion(0.74, 0.75, None).approved)
        self.assertFalse(evaluate_promotion(0.80, 0.75, 0.80).approved)
        self.assertTrue(evaluate_promotion(0.81, 0.75, 0.80).approved)
        self.assertTrue(evaluate_promotion(0.76, 0.75, None).approved)

    def test_promotion_rejects_non_finite_auc(self):
        with self.assertRaises(ValueError):
            evaluate_promotion(float("nan"), 0.75, None)


if __name__ == "__main__":
    unittest.main()
