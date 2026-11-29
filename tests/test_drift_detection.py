import unittest

import numpy as np

from drift_detection import DriftMonitor, build_score_reference


class DriftDetectionTests(unittest.TestCase):
    def test_reference_uses_normalized_score_bins(self):
        reference = build_score_reference(
            np.array([0.1, 0.2, 0.5, 1.0, 2.0]),
            threshold=1.0,
        )

        self.assertEqual(reference["schema_version"], 1)
        self.assertEqual(reference["expected_proportions"], [0.4, 0.2, 0.2, 0.2])

    def test_monitor_waits_for_minimum_window_before_reporting_drift(self):
        monitor = DriftMonitor(
            {
                "schema_version": 1,
                "bin_upper_bounds": [0.5, 1.0, 2.0],
                "expected_proportions": [0.8, 0.1, 0.08, 0.02],
            },
            window_size=4,
            min_samples=3,
        )

        first_status = monitor.observe(3.0, threshold=1.0)
        self.assertIsNone(first_status["psi"])
        self.assertFalse(first_status["drift_detected"])

        monitor.observe(3.0, threshold=1.0)
        final_status = monitor.observe(3.0, threshold=1.0)
        self.assertGreater(final_status["psi"], 0.2)
        self.assertTrue(final_status["drift_detected"])

    def test_monitor_uses_only_the_latest_bounded_window(self):
        monitor = DriftMonitor(
            {
                "schema_version": 1,
                "bin_upper_bounds": [0.5, 1.0, 2.0],
                "expected_proportions": [0.0, 0.0, 0.0, 1.0],
            },
            window_size=2,
            min_samples=2,
        )

        monitor.observe(3.0, threshold=1.0)
        monitor.observe(0.1, threshold=1.0)
        status = monitor.observe(0.1, threshold=1.0)

        self.assertEqual(status["sample_count"], 2)
        self.assertEqual(status["observed_proportions"], [1.0, 0.0, 0.0, 0.0])

    def test_invalid_score_reference_is_rejected(self):
        with self.assertRaises(ValueError):
            DriftMonitor(
                {
                    "schema_version": 1,
                    "bin_upper_bounds": [0.5, 1.0, 2.0],
                    "expected_proportions": [0.5, 0.5],
                }
            )


if __name__ == "__main__":
    unittest.main()
