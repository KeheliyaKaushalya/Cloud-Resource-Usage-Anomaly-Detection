"""Offline tests of the monitoring rule API checker."""
import unittest

from scripts.alerts_smoke import EXPECTED, verify


class AlertVerifierTests(unittest.TestCase):
    def setUp(self):
        self.rules = [dict(name=name, health="ok", type="alerting", state="inactive")
                      for name in sorted(EXPECTED)]
        self.group = dict(name="cloud-anomaly", rules=self.rules)
        self.body = dict(status="success", data=dict(groups=[self.group]))

    def test_healthy_evaluation_with_active_alerts(self):
        self.rules[0]["state"] = "firing"
        self.rules[1]["state"] = "pending"
        states = verify(self.body)
        self.assertEqual(len(states), 6)
        self.assertEqual(states[self.rules[0]["name"]], "firing")

    def test_missing_rule(self):
        self.rules.pop()
        with self.assertRaises(ValueError):
            verify(self.body)

    def test_duplicate_rule(self):
        self.rules.append(self.rules[0])
        with self.assertRaises(ValueError):
            verify(self.body)

    def test_missing_group(self):
        self.group["name"] = "unrelated"
        with self.assertRaises(ValueError):
            verify(self.body)

    def test_no_evaluation(self):
        self.rules[0]["health"] = "unknown"
        with self.assertRaises(ValueError):
            verify(self.body)

    def test_error_reported(self):
        self.rules[0]["lastError"] = "invalid query"
        with self.assertRaisesRegex(ValueError, "invalid query"):
            verify(self.body)

    def test_invalid_state(self):
        self.rules[0]["state"] = "unknown"
        with self.assertRaises(ValueError):
            verify(self.body)

    def test_api_failure(self):
        with self.assertRaises(ValueError):
            verify({"status": "error"})
