import unittest
from datetime import datetime, timedelta, timezone

from retrain_on_drift import DEFAULT_COOLDOWN, should_retrain


class DriftRetrainingTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 11, 29, tzinfo=timezone.utc)

    def test_retraining_requires_enabled_detected_drift(self):
        self.assertFalse(
            should_retrain(
                {"enabled": True, "drift_detected": False},
                None,
                self.now,
            )
        )
        with self.assertRaises(RuntimeError):
            should_retrain(
                {"enabled": False, "drift_detected": True},
                None,
                self.now,
            )

    def test_retraining_respects_cooldown(self):
        status = {"enabled": True, "drift_detected": True}
        self.assertFalse(
            should_retrain(
                status,
                self.now - DEFAULT_COOLDOWN + timedelta(minutes=1),
                self.now,
            )
        )
        self.assertTrue(
            should_retrain(
                status,
                self.now - DEFAULT_COOLDOWN,
                self.now,
            )
        )


if __name__ == "__main__":
    unittest.main()
