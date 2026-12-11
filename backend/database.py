import os
from src.paths import PROJECT_ROOT
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, Boolean
from sqlalchemy.engine import URL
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

# Database connection
DATABASE_URL = os.getenv("DATABASE_URL") or URL.create(
    "sqlite", database=str(PROJECT_ROOT / "anomaly_db.sqlite3")
)
engine = create_engine(DATABASE_URL, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    Base.metadata.create_all(bind=engine)

if __name__ == "__main__":
    init_db()
    print("Database tables created successfully!")