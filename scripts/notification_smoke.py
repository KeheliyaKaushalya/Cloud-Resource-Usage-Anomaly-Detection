"""Check discovery, then send and resolve one uniquely identified local probe."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
import time
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from uuid import uuid4


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request(service, path, data=None):
    default = {"ALERTMANAGER": 9093, "MAILPIT": 8025, "PROMETHEUS": 9090}[service]
    port = int(os.environ.get(service + "_PORT", str(default)))
    if not 1 <= port <= 65535:
        raise ValueError("Invalid local port")
    body = None if data is None else json.dumps(data).encode()
    req = Request(f"http://127.0.0.1:{port}{path}", data=body,
                  headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({}), LocalOnly()).open(req, timeout=5) as response:
        return response.read()


def read(service, path):
    return json.loads(request(service, path))


def connected():
    request("ALERTMANAGER", "/-/ready")
    state = read("PROMETHEUS", "/api/v1/alertmanagers")
    targets = state["data"]["activeAlertmanagers"]
    if not any(t["url"] == "http://alertmanager:9093/api/v2/alerts" for t in targets):
        return False
    return isinstance(read("MAILPIT", "/api/v1/messages?limit=1")["messages"], list)


def received(subject):
    messages = read("MAILPIT", "/api/v1/messages?limit=100")["messages"]
    return any(m["Subject"] == subject for m in messages)


def wait_for(check, label, timeout=90):
    end = time.monotonic() + timeout
    error = "no matching result"
    while True:
        try:
            if check():
                return
        except (OSError, ValueError, KeyError, TypeError) as exc:
            error = str(exc)
        if time.monotonic() >= end:
            raise SystemExit(f"Timed out checking {label}: {error}")
        time.sleep(2)


def probe():
    token = uuid4().hex[:12]
    start = datetime.now(timezone.utc) - timedelta(seconds=2)
    alert = {"labels": {"alertname": "CloudNotificationProbe", "severity": "info",
                        "probe_id": token},
             "annotations": {"summary": "Local notification delivery test"},
             "startsAt": start.isoformat(),
             "endsAt": (start + timedelta(minutes=5)).isoformat()}
    path = "/api/v2/alerts"
    suffix = " CloudNotificationProbe " + token
    request("ALERTMANAGER", path, [alert])
    try:
        wait_for(lambda: received("[FIRING]" + suffix), "probe firing email")
    finally:
        alert["endsAt"] = datetime.now(timezone.utc).isoformat()
        request("ALERTMANAGER", path, [alert])
    wait_for(lambda: received("[RESOLVED]" + suffix), "probe recovery email")
    return token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Do not post any alerts")
    parser.add_argument("--ci-outage", action="store_true",
                        help="Also require a backend outage email in an empty CI inbox")
    args = parser.parse_args()
    wait_for(connected, "Alertmanager discovery and inbox readiness")
    result = {"alertmanager_discovered": True, "inbox_ready": True}
    if args.ci_outage:
        wait_for(lambda: received("[FIRING] CloudBackendDown"), "real outage email", 180)
        result["prometheus_outage_delivered"] = True
    if not args.check_only:
        result.update(probe_id=probe(), firing_delivered=True, resolved_delivered=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
