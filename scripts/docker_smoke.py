"""Exercise the deployed API from the dashboard container; use only a test DB.

Seed prints a committed request ID; verify checks that exact request after
container recreation. It never retries a POST or assumes a fixed prediction.
"""
import argparse
from datetime import datetime, timedelta, timezone
import re
from uuid import uuid4

from dashboard.api_client import APIClient


def verify(client, request_id):
    if not re.fullmatch(r"[0-9a-f]{32}", request_id):
        raise ValueError("Expected a committed batch request ID")
    client.health()
    model = client.model_info()
    if model.model_type != "Random Forest":
        raise RuntimeError("Unexpected serving model")
    page = client.history(request_id=request_id, limit=10)
    rows = sorted(page.items, key=lambda item: item.request_index)
    if (len(rows) != 2 or [row.request_index for row in rows] != [0, 1]
            or any(row.request_id != request_id for row in rows)
            or [row.cpu_usage for row in rows] != [85.5, 25.5]
            or not rows[0].user_id.startswith("docker_smoke_")
            or rows[0].user_id != rows[1].user_id
            or not rows[0].bundle_sha256
            or rows[0].bundle_sha256 != rows[1].bundle_sha256):
        raise RuntimeError("Persisted batch does not match the smoke-test input")
    for row in rows:
        if client.prediction_detail(row.id) != row:
            raise RuntimeError("History and individual prediction differ")
    return rows


def seed(client):
    client.health()
    model = client.model_info()
    if model.model_type != "Random Forest" or "Web_Service" not in model.workload_types:
        raise RuntimeError("Unexpected model contract")
    now = datetime.now(timezone.utc).replace(microsecond=0)
    user = "docker_smoke_" + uuid4().hex
    readings = [{"CPU_Usage": cpu, "Memory_Usage": 70.2, "Disk_IO": 150.3,
                 "Network_IO": 90.1, "Workload_Type": "Web_Service", "User_ID": user,
                 "timestamp": (now + timedelta(seconds=i)).isoformat()}
                for i, cpu in enumerate((85.5, 25.5))]
    saved = client.predict_batch(readings)
    rows = verify(client, saved.request_id)
    for index, (row, result) in enumerate(zip(rows, saved.result.results, strict=True)):
        if (row.user_id != user or row.request_index != index
                or row.prediction != result.prediction
                or row.anomaly_probability != result.anomaly_probability
                or row.decision_threshold != result.decision_threshold):
            raise RuntimeError("Prediction response and stored record differ")
    return saved.request_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-request", help="Check a previous smoke-test request (no writes)")
    args = parser.parse_args(argv)
    client = APIClient(timeout=(5.0, 90.0))
    if args.verify_request is not None:
        verify(client, args.verify_request)
        print("Persisted batch verified: " + args.verify_request)
    else:
        print(seed(client))


if __name__ == "__main__":
    main()
