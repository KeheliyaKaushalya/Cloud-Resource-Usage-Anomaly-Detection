"""Bounded CSV input and spreadsheet-safe exports; independent of Streamlit."""
import csv
import io
import re

from pydantic import ValidationError

from backend.config import MAX_BATCH_SIZE
from backend.schemas import CloudMetrics

NUMERIC_FIELDS = ("CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO")
INPUT_FIELDS = (*NUMERIC_FIELDS, "Workload_Type", "User_ID", "timestamp")
MAX_CSV_BYTES = 2 * 1024 * 1024
MAX_ISSUES = 20
RESULT_FIELDS = ("source_row", *INPUT_FIELDS, "prediction", "classification",
                 "anomaly_probability", "confidence", "decision_threshold", "request_id")
HISTORY_FIELDS = ("id", "request_id", "request_index", "reading_timestamp", "recorded_at",
                  "cpu_usage", "memory_usage", "disk_io", "network_io", "workload_type",
                  "user_id", "prediction", "classification", "anomaly_probability",
                  "confidence", "decision_threshold", "model_name", "bundle_sha256")
NUMBER_PATTERN = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


class CSVInputError(ValueError):
    def __init__(self, issues):
        self.issues = tuple(issues)
        super().__init__("; ".join(self.issues))


def parse_upload(data: bytes, workload_types) -> list[dict]:
    """Return validated JSON-ready readings in input order, or reject the entire file."""
    if not data or len(data) > MAX_CSV_BYTES:
        raise CSVInputError(["CSV must be nonempty and at most 2 MiB."])
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise CSVInputError(["Use UTF-8 CSV encoding."]) from None
    if "\x00" in text:
        raise CSVInputError(["CSV contains invalid NUL characters."])
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    issues, readings, seen = [], [], set()
    allowed = set(workload_types)
    try:
        header = next(reader, [])
        header = ["timestamp" if name == "Timestamp" else name for name in header]
        if len(header) != len(INPUT_FIELDS) or set(header) != set(INPUT_FIELDS):
            raise CSVInputError(["CSV must contain exactly these unique columns: " + ", ".join(INPUT_FIELDS) + " (Timestamp also accepted)."])
        for row_number, values in enumerate(reader, start=1):
            if row_number > MAX_BATCH_SIZE:
                raise CSVInputError([f"CSV must contain at most {MAX_BATCH_SIZE} data rows. No automatic splitting is performed."])
            if len(values) != len(header):
                issues.append(f"Data row {row_number}: expected {len(header)} fields.")
            else:
                raw = dict(zip(header, values))
                numeric_errors = []
                for name in NUMERIC_FIELDS:
                    value = raw[name].strip()
                    if not NUMBER_PATTERN.fullmatch(value):
                        numeric_errors.append(f"Data row {row_number}: {name} must be a finite number.")
                    else:
                        raw[name] = float(value)
                if numeric_errors:
                    issues.extend(numeric_errors)
                else:
                    try:
                        reading = CloudMetrics.model_validate(raw)
                    except ValidationError as exc:
                        issues.extend(f"Data row {row_number}: {'.'.join(map(str, error['loc']))}: {error['msg']}"
                                      for error in exc.errors(include_input=False, include_context=False, include_url=False))
                    else:
                        key = (reading.User_ID, reading.timestamp)
                        if reading.Workload_Type not in allowed:
                            issues.append(f"Data row {row_number}: unsupported Workload_Type.")
                        elif key in seen:
                            issues.append(f"Data row {row_number}: duplicate user and normalized timestamp.")
                        else:
                            readings.append(reading.model_dump(mode="json"))
                        seen.add(key)
            if len(issues) >= MAX_ISSUES:
                raise CSVInputError(issues[:MAX_ISSUES] + ["Stopped after the first 20 validation issues."])
    except csv.Error:
        raise CSVInputError(["Malformed CSV quoting or oversized field."]) from None
    if issues:
        raise CSVInputError(issues)
    if not readings:
        raise CSVInputError(["CSV must contain at least one data row."])
    return readings


def spreadsheet_cell(value):
    # Prefix text that spreadsheet programs could interpret as a formula. Numeric
    # values remain numeric. This is an export representation, not a DB mutation.
    if isinstance(value, str) and (value.lstrip().startswith(("=", "+", "-", "@"))
                                   or value.startswith(("\t", "\r", "\n"))):
        return "'" + value
    return value


def csv_bytes(rows, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\r\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({name: spreadsheet_cell(row.get(name)) for name in fields})
    return buffer.getvalue().encode("utf-8-sig")


def template_csv(workload_type="Web_Service"):
    row = dict(CPU_Usage=85.5, Memory_Usage=70.2, Disk_IO=150.3, Network_IO=90.1,
               Workload_Type=workload_type, User_ID="user_1", timestamp="2025-07-01T10:30:00")
    return csv_bytes([row, dict(row, CPU_Usage=25.5, timestamp="2025-07-01T10:31:00")], INPUT_FIELDS)


def batch_rows(readings, saved):
    """Join by verified request indexes, never by sorted timestamps."""
    if len(readings) != saved.result.total or [r.index for r in saved.result.results] != list(range(len(readings))):
        raise ValueError("Batch response does not match submitted readings.")
    return [{"source_row": result.index + 1, **readings[result.index],
             **result.model_dump(exclude={"index"}),
             "classification": "Anomaly" if result.prediction else "Normal",
             "request_id": saved.request_id} for result in saved.result.results]


def history_rows(items):
    return [{**item.model_dump(mode="json"),
             "classification": "Anomaly" if item.prediction else "Normal"} for item in items]
