"""Transactional persistence and bounded history queries; no HTTP or ML code."""
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import select

from backend.database import PredictionEvent


class PredictionRepository:
    def __init__(self, sessions):
        self.sessions = sessions

    def save_request(self, readings, results, *, model_name, bundle_sha256):
        """Commit the entire request together, or roll back and propagate failure."""
        if not readings or len(readings) != len(results):
            raise ValueError("Prediction count must match readings")
        request_id = uuid4().hex
        recorded_at = datetime.now(timezone.utc).replace(tzinfo=None)
        events = [PredictionEvent(
            request_id=request_id, request_index=index,
            reading_timestamp=reading["timestamp"], recorded_at=recorded_at,
            cpu_usage=reading["CPU_Usage"], memory_usage=reading["Memory_Usage"],
            disk_io=reading["Disk_IO"], network_io=reading["Network_IO"],
            workload_type=reading["Workload_Type"], user_id=reading["User_ID"],
            prediction=result["prediction"], anomaly_probability=result["anomaly_probability"],
            confidence=result["confidence"], decision_threshold=result["decision_threshold"],
            model_name=model_name, bundle_sha256=bundle_sha256,
        ) for index, (reading, result) in enumerate(zip(readings, results))]
        # sessionmaker.begin() handles commit, rollback and close even on failure.
        with self.sessions.begin() as session:
            session.add_all(events)
        return request_id

    def list_events(self, *, limit=50, before_id=None, user_id=None, prediction=None, request_id=None):
        if not 1 <= limit <= 100:
            raise ValueError("History limit must be between 1 and 100")
        query = select(PredictionEvent)
        if before_id is not None:
            query = query.where(PredictionEvent.id < before_id)
        if user_id is not None:
            query = query.where(PredictionEvent.user_id == user_id)
        if prediction is not None:
            query = query.where(PredictionEvent.prediction == prediction)
        if request_id is not None:
            query = query.where(PredictionEvent.request_id == request_id)
        query = query.order_by(PredictionEvent.id.desc()).limit(limit + 1)
        with self.sessions() as session:
            rows = list(session.scalars(query))
        cursor = rows[limit - 1].id if len(rows) > limit else None
        return rows[:limit], cursor

    def get_event(self, event_id):
        with self.sessions() as session:
            return session.get(PredictionEvent, event_id)
