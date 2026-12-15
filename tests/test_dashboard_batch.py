"""CSV workflow, HTTP batch contract and persisted export regression tests."""
import csv
import io

import pytest
import requests

from dashboard.api_client import APIClient, APIError
from dashboard.batch import (CSVInputError, INPUT_FIELDS, RESULT_FIELDS, HISTORY_FIELDS,
                             MAX_CSV_BYTES, parse_upload, template_csv, csv_bytes,
                             batch_rows, history_rows, spreadsheet_cell)
from test_dashboard_api import Response, fake_transport, through_http_contract

WORKLOADS = ["Web_Service", "Backup"]
REQUEST_ID = "a" * 32


def encode(rows, header=INPUT_FIELDS):
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue().encode()


def row(**changes):
    original = dict(zip(INPUT_FIELDS, [85.5, 70.2, 150.3, 90.1, "Web_Service", "user_1", "2025-07-01T10:30:00"]))
    original.update(changes)
    return [original[key] for key in INPUT_FIELDS]


def decode(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def test_template_roundtrip():
    readings = parse_upload(template_csv(), WORKLOADS)
    assert len(readings) == 2
    assert readings[0]["CPU_Usage"] == 85.5
    assert readings[1]["timestamp"] == "2025-07-01T10:31:00"


def test_reordered_headers_and_timestamp_alias():
    header = ["Timestamp" if name == "timestamp" else name for name in reversed(INPUT_FIELDS)]
    readings = parse_upload(encode([list(reversed(row(User_ID="  user_1  ", timestamp="2025-07-01T16:00:00+05:30")))], header), WORKLOADS)
    assert readings[0]["User_ID"] == "user_1"
    assert readings[0]["timestamp"] == "2025-07-01T10:30:00"


@pytest.mark.parametrize("data", [b"", b"\xff", b"a\x00b", b"x"*(MAX_CSV_BYTES+1), encode([]),
                                   encode([row()], INPUT_FIELDS[:-1]),
                                   encode([row()], (*INPUT_FIELDS, "Anomaly_Label")),
                                   encode([row()], (*INPUT_FIELDS, "Timestamp")),
                                   encode([row()], (*INPUT_FIELDS[:-1], "CPU_Usage")),
                                   encode([row()[:-1]]), encode([row()+["extra"]]),
                                   encode([])+b'"unclosed'])
def test_bad_file_rejected(data):
    with pytest.raises(CSVInputError):
        parse_upload(data, WORKLOADS)


@pytest.mark.parametrize("changes", [{"CPU_Usage": 101}, {"Memory_Usage": -1}, {"Disk_IO": -1},
                                     {"Network_IO": 1e13}, {"CPU_Usage": "NaN"}, {"CPU_Usage": "inf"},
                                     {"CPU_Usage": "1e999"}, {"CPU_Usage": "True"}, {"CPU_Usage": ""},
                                     {"CPU_Usage": "1_0"}, {"timestamp": "invalid"}, {"timestamp": "2025-07-01"},
                                     {"User_ID": " "}, {"User_ID": "a"*129}, {"Workload_Type": "Unknown"}])
def test_bad_row_rejects_entire_file(changes):
    with pytest.raises(CSVInputError, match="Data row 2"):
        parse_upload(encode([row(), row(**changes)]), WORKLOADS)


def test_duplicate_normalized_timestamp():
    with pytest.raises(CSVInputError, match="duplicate"):
        parse_upload(encode([row(), row(timestamp="2025-07-01T16:00:00+05:30", User_ID=" user_1 ")]), WORKLOADS)
    assert len(parse_upload(encode([row(), row(User_ID="user_2")]), WORKLOADS)) == 2


def test_batch_limit():
    rows = [row(User_ID=f"user_{i}") for i in range(1001)]
    assert len(parse_upload(encode(rows[:1000]), WORKLOADS)) == 1000
    with pytest.raises(CSVInputError, match="at most 1000"):
        parse_upload(encode(rows), WORKLOADS)


def test_issue_limit():
    with pytest.raises(CSVInputError) as error:
        parse_upload(encode([row(CPU_Usage="bad")]*30), WORKLOADS)
    assert len(error.value.issues) == 21


@pytest.mark.parametrize("text", ["=1+1", "+1", "-cmd", "@SUM(A1)", "  =x", "\ttext", "\rtext", "\ntext"])
def test_export_formula_safety(text):
    assert spreadsheet_cell(text) == "'"+text
    assert spreadsheet_cell(-1) == -1
    assert spreadsheet_cell("normal") == "normal"
    assert decode(csv_bytes([{"User_ID": text}], ["User_ID"]))[0]["User_ID"] == "'"+text


def batch_response():
    return {"total": 2, "anomalies_detected": 1, "results": [
        {"index": 0, "prediction": 1, "anomaly_probability": .9, "confidence": .9, "decision_threshold": .5},
        {"index": 1, "prediction": 0, "anomaly_probability": .2, "confidence": .8, "decision_threshold": .5}]}


def test_client_batch_posts_once_and_joins_rows():
    readings = parse_upload(template_csv(), WORKLOADS)
    transport, calls = fake_transport(Response(body=batch_response(), headers={"X-Prediction-Request-ID": REQUEST_ID}))
    saved = APIClient(transport=transport).predict_batch(readings)
    assert len(calls) == 1
    assert calls[0][0] == ("POST", "http://127.0.0.1:8000/predict/batch")
    assert calls[0][1]["json"] == {"metrics": readings}
    assert calls[0][1]["allow_redirects"] is False
    rows = decode(csv_bytes(batch_rows(readings, saved), RESULT_FIELDS))
    assert [r["source_row"] for r in rows] == ["1", "2"]
    assert [r["classification"] for r in rows] == ["Anomaly", "Normal"]
    assert all(r["request_id"] == REQUEST_ID for r in rows)


@pytest.mark.parametrize("kind", ["total", "count", "index", "anomalies", "header", "probability"])
def test_incompatible_batch_response(kind):
    body = batch_response()
    headers = {"X-Prediction-Request-ID": REQUEST_ID}
    if kind == "total": body["total"] = 3
    elif kind == "count": body["results"].pop()
    elif kind == "index": body["results"].reverse()
    elif kind == "anomalies": body["anomalies_detected"] = 2
    elif kind == "header": headers.clear()
    else: body["results"][0]["anomaly_probability"] = 2
    transport, calls = fake_transport(Response(body=body, headers=headers))
    with pytest.raises(APIError) as error:
        APIClient(transport=transport).predict_batch(parse_upload(template_csv(), WORKLOADS))
    assert error.value.outcome_unknown
    assert len(calls) == 1


def test_batch_timeout_not_retried():
    transport, calls = fake_transport(requests.Timeout())
    with pytest.raises(APIError) as error:
        APIClient(transport=transport).predict_batch(parse_upload(template_csv(), WORKLOADS))
    assert error.value.outcome_unknown
    assert len(calls) == 1


def test_batch_real_contract_and_history_export(client):
    api = through_http_contract(client)
    # Unsorted input timestamps intentionally exercise request-order restoration.
    readings = parse_upload(encode([row(User_ID="=formula"), row(timestamp="2025-07-01T10:29:00", CPU_Usage=25.5, User_ID="=formula")]), WORKLOADS)
    saved = api.predict_batch(readings)
    assert saved.result.total == 2
    batch = batch_rows(readings, saved)
    assert [r["prediction"] for r in batch] == [1, 0]
    page = api.history(request_id=saved.request_id)
    stored = sorted(page.items, key=lambda r:r.request_index)
    assert [r.prediction for r in stored] == [1, 0]
    assert [r.cpu_usage for r in stored] == [85.5, 25.5]
    assert all(r.user_id == "=formula" for r in stored)
    exported = decode(csv_bytes(history_rows(stored), HISTORY_FIELDS))
    assert all(r["user_id"] == "'=formula" for r in exported)
    assert exported[0]["model_name"] == "Random Forest"
    assert exported[0]["request_id"] == saved.request_id
    assert decode(csv_bytes(batch, RESULT_FIELDS))[0]["User_ID"] == "'=formula"


def test_backend_rejects_invalid_batch_without_persisting(client):
    api = through_http_contract(client)
    readings = parse_upload(template_csv(), WORKLOADS)
    readings[1]["CPU_Usage"] = 125
    with pytest.raises(APIError) as error:
        api.predict_batch(readings)
    assert error.value.status == 422
    assert "body.metrics.1.CPU_Usage" in error.value.issues
    assert api.history().items == []
