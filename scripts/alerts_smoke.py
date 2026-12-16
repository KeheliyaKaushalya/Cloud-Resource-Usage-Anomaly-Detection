"""Check the live Prometheus rule group without changing any services or data."""
import json
import os
import time
from urllib.request import urlopen

EXPECTED = {
    "CloudBackendDown", "CloudHighServerErrors", "CloudSlowInference",
    "CloudHighDrift", "CloudStaleDriftReport", "CloudDriftReportUnavailable",
}


def verify(body):
    if body.get("status") != "success":
        raise ValueError("Prometheus query failed")
    groups = [g for g in body["data"]["groups"] if g["name"] == "cloud-anomaly"]
    if len(groups) != 1:
        raise ValueError("Expected exactly one cloud-anomaly rule group")
    rules = groups[0]["rules"]
    if len(rules) != len(EXPECTED) or {r["name"] for r in rules} != EXPECTED:
        raise ValueError("Missing or duplicate alert rules")
    states = {}
    for rule in rules:
        name = rule["name"]
        if rule["type"] != "alerting" or rule["health"] != "ok" or rule.get("lastError"):
            raise ValueError(f"{name}: {rule.get('lastError') or rule['health']}")
        if rule["state"] not in ("inactive", "pending", "firing"):
            raise ValueError(f"{name}: unexpected state")
        states[name] = rule["state"]
    return states


def main():
    port = int(os.environ.get("PROMETHEUS_PORT", "9090"))
    url = f"http://127.0.0.1:{port}/api/v1/rules?type=alert"
    deadline = time.monotonic() + 90
    while True:
        try:
            with urlopen(url, timeout=5) as response:
                states = verify(json.load(response))
            print(json.dumps({"rules_verified": len(states), "states": states}, indent=2))
            return
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if time.monotonic() >= deadline:
                raise SystemExit(f"Alert verification failed: {exc}") from exc
            time.sleep(3)


if __name__ == "__main__":
    main()
