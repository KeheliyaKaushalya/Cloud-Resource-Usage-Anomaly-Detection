import os
from src.paths import PROJECT_ROOT
from sqlalchemy import (create_engine, Column, Integer, Float, String, DateTime,
                        Boolean, Index, UniqueConstraint, CheckConstraint)
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

Base = declarative_base()

class Prediction(Base):
    __tablename__ = 'predictions'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    cpu_usage = Column(Float)
    memory_usage = Column(Float)
    disk_io = Column(Float)
    network_io = Column(Float)
    workload_type = Column(String(50))
    user_id = Column(String(100))
    prediction = Column(Integer)  # 0=normal, 1=anomaly
    anomaly_probability = Column(Float)
    confidence = Column(Float)
    model_version = Column(String(50))
    pipeline_run = Column(String(100))

class ModelMetrics(Base):
    __tablename__ = 'model_metrics'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    model_name = Column(String(100))
    model_version = Column(String(50))
    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)
    auc_roc = Column(Float)
    training_samples = Column(Integer)
    
class DataQuality(Base):
    __tablename__ = 'data_quality'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    pipeline_run = Column(String(100))
    total_records = Column(Integer)
    null_count = Column(Integer)
    duplicate_count = Column(Integer)
    validation_passed = Column(Boolean)
    error_message = Column(String(500))

class PredictionEvent(Base):
    """API inference history; legacy predictions are deliberately left intact."""
    __tablename__ = "prediction_events"
    __table_args__ = (
        UniqueConstraint("request_id", "request_index", name="uq_prediction_event_request_row"),
        CheckConstraint("prediction IN (0, 1)", name="ck_prediction_event_label"),
        CheckConstraint("anomaly_probability >= 0 AND anomaly_probability <= 1", name="ck_event_probability"),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_event_confidence"),
        Index("ix_prediction_events_user_id_id", "user_id", "id"),
        Index("ix_prediction_events_prediction_id", "prediction", "id"),
        {"sqlite_autoincrement": True},
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(String(32), nullable=False)
    request_index = Column(Integer, nullable=False)
    # Store UTC without timezone in SQL for consistent SQLite behavior.
    reading_timestamp = Column(DateTime, nullable=False)
    recorded_at = Column(DateTime, nullable=False)
    cpu_usage = Column(Float, nullable=False)
    memory_usage = Column(Float, nullable=False)
    disk_io = Column(Float, nullable=False)
    network_io = Column(Float, nullable=False)
    workload_type = Column(String(128), nullable=False)
    user_id = Column(String(128), nullable=False)
    prediction = Column(Integer, nullable=False)
    anomaly_probability = Column(Float, nullable=False)
    confidence = Column(Float, nullable=False)
    decision_threshold = Column(Float, nullable=False)
    model_name = Column(String(100), nullable=False)
    bundle_sha256 = Column(String(64), nullable=True)


def default_database_url():
    return URL.create("sqlite", database=str(PROJECT_ROOT / "anomaly_db.sqlite3"))


def configured_database_url():
    return os.getenv("DATABASE_URL") or default_database_url()


class Database:
    """An application-owned engine and session factory, not a shared Session."""

    def __init__(self, url):
        url = make_url(url)
        if url.get_backend_name() == "sqlite" and (not url.database or url.database == ":memory:"
                                                   or url.query.get("mode") == "memory"):
            raise ValueError("Prediction history requires a persistent SQLite file")
        self.engine = create_engine(url, future=True, pool_pre_ping=True, hide_parameters=True)
        self.sessions = sessionmaker(bind=self.engine, autoflush=False, expire_on_commit=False)

    def initialize(self):
        Base.metadata.create_all(bind=self.engine)

    def close(self):
        self.engine.dispose()


# Legacy imports and the manual initialization command remain supported.
# Creating an engine does not open a database connection until it is used.
DATABASE_URL = configured_database_url()
engine = create_engine(DATABASE_URL, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    Base.metadata.create_all(bind=engine)


if __name__ == "__main__":
    init_db()
    engine.dispose()
    print("Database tables created successfully!")
