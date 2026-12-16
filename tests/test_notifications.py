"""Local notification contracts, with no Docker or external network dependency."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import notification_smoke as smoke

ROOT = Path(__file__).resolve().parents[1]


class NotificationTests(unittest.TestCase):
    def test_prometheus_config_keeps_existing_rules_and_jobs(self):
        base = (ROOT / "monitoring/prometheus.yml").read_text()
        overlay = (ROOT / "monitoring/notifications/prometheus.yml").read_text()
        self.assertEqual(overlay.split("\nalerting:")[0].strip(), base.strip())
        self.assertIn("alertmanager:9093", overlay)

    def test_loopback_ports_and_no_published_smtp(self):
        text = (ROOT / "docker/docker-compose.notifications.yml").read_text()
        self.assertEqual(text.count('127.0.0.1:'), 2)
        self.assertNotIn(':1025', text)

    def test_local_delivery(self):
        text = (ROOT / "monitoring/notifications/alertmanager.yml").read_text()
        for expected in ("mailpit:1025", "send_resolved: true", "operator@cloud.test",
                         "group_by: [alertname, probe_id]"):
            self.assertIn(expected, text)

    def test_discovery(self):
        targets = [{"url": "http://alertmanager:9093/api/v2/alerts"}]
        with patch.object(smoke, "request"), patch.object(smoke, "read", side_effect=[
            {"data": {"activeAlertmanagers": targets}}, {"messages": []}
        ]):
            self.assertTrue(smoke.connected())

    def test_no_target(self):
        with patch.object(smoke, "request"), patch.object(smoke, "read",
                         return_value={"data": {"activeAlertmanagers": []}}):
            self.assertFalse(smoke.connected())

    def test_old_email_does_not_pass(self):
        with patch.object(smoke, "read", return_value={"messages": [{"Subject": "probe old"}]}):
            self.assertFalse(smoke.received("probe new"))
            self.assertTrue(smoke.received("probe old"))

    def test_probe_matches_both_messages_and_resolves_same_alert(self):
        posts = []
        def save(service, path, data):
            self.assertEqual((service, path), ("ALERTMANAGER", "/api/v2/alerts"))
            posts.append(copy.deepcopy(data[0]))
        with patch.object(smoke, "request", side_effect=save), patch.object(
                smoke, "received", return_value=True) as received:
            token = smoke.probe()
        self.assertEqual(posts[0]["labels"], posts[1]["labels"])
        self.assertLess(posts[1]["endsAt"], posts[0]["endsAt"])
        self.assertEqual([c.args[0] for c in received.call_args_list],
                         [f"[{s}] CloudNotificationProbe {token}" for s in ("FIRING", "RESOLVED")])

    def test_probe_cleanup_on_timeout(self):
        with patch.object(smoke, "request") as post, patch.object(
                smoke, "wait_for", side_effect=SystemExit("timeout")):
            with self.assertRaises(SystemExit):
                smoke.probe()
        self.assertEqual(post.call_count, 2)

    def test_check_only_skips_probe(self):
        with patch("sys.argv", ["check", "--check-only"]), patch.object(smoke, "wait_for"), \
                patch.object(smoke, "probe") as probe, patch("builtins.print"):
            smoke.main()
            probe.assert_not_called()
