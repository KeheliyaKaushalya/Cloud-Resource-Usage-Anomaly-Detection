import unittest
from unittest.mock import Mock
from cloud_demo import PRESETS, batch_rows, reading, scenario


class DemoTests(unittest.TestCase):
    def test_limits(self):
        for preset in PRESETS.values():
            item = reading(*preset)
            self.assertTrue(0 <= item["CPU_Usage"] <= 100)
            self.assertTrue(0 <= item["Memory_Usage"] <= 100)
            self.assertEqual(item["User_ID"], "demo_user")

    def test_timeline(self):
        items = scenario("Web_Service")
        self.assertEqual(len(items), 24)
        self.assertEqual({x["Workload_Type"] for x in items}, {"Web_Service"})
        self.assertEqual([x["CPU_Usage"] for x in items], [35]*8 + [98]*8 + [35]*8)
        for a, b in zip(items, items[1:]):
            self.assertEqual((b["timestamp"] - a["timestamp"]).total_seconds(), 60)

    def test_export(self):
        service = Mock()
        service.predict_batch.return_value = {"results": [
            dict(index=i, prediction=int(i >= 12), anomaly_probability=i/24,
                 decision_threshold=0.5) for i in range(24)]}
        rows = batch_rows(service, "Web_Service")
        self.assertEqual(len(rows), 24)
        self.assertEqual(rows[12]["anomaly_probability"], 0.5)
        self.assertEqual(sum(r["prediction"] for r in rows), 12)
        service.predict_batch.assert_called_once_with(scenario("Web_Service"))

    def test_incomplete_response(self):
        service = Mock()
        service.predict_batch.return_value = {"results": [{"index": 1}]}
        with self.assertRaises(ValueError):
            batch_rows(service, "Web_Service")
