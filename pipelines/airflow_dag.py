from __future__ import annotations

from datetime import datetime, timedelta
from importlib import import_module
import os
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import pandas as pd
import requests


class _FallbackDAG:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs


class _FallbackOperator:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs

    def __rshift__(self, other: Any) -> Any:
        return other


try:
    DAG = import_module("airflow").DAG
    PythonOperator = import_module("airflow.operators.python").PythonOperator
    BashOperator = import_module("airflow.operators.bash").BashOperator
except ModuleNotFoundError:
    DAG = _FallbackDAG
    PythonOperator = _FallbackOperator
    BashOperator = _FallbackOperator


default_args = {
    "owner": "ml-team",
    "depends_on_past": False,
    "start_date": datetime(2026, 4, 1),
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 3,
    "retry_delay": timedelta(minutes=5),
}


dag = DAG(
    "cloud_anomaly_detection_pipeline",
    default_args=default_args,
    description="ETL and ML pipeline for cloud anomaly detection",
    schedule_interval="0 */6 * * *",
    catchup=False,
)


def extract_cloud_metrics(**context):
    """Extract metrics from cloud providers."""
    try:
        boto3 = import_module("boto3")
    except ModuleNotFoundError as exc:
        raise RuntimeError("boto3 is required to extract cloud metrics") from exc

    cloudwatch = boto3.client("cloudwatch", region_name="us-east-1")

    end_time = datetime.utcnow()
    start_time = end_time - timedelta(hours=6)

    response = cloudwatch.get_metric_statistics(
        Namespace="AWS/EC2",
        MetricName="CPUUtilization",
        Dimensions=[{"Name": "InstanceId", "Value": "i-1234567890abcdef0"}],
        StartTime=start_time,
        EndTime=end_time,
        Period=300,
        Statistics=["Average"],
    )

    df = pd.DataFrame(response["Datapoints"])
    work_root = os.getenv("METRICS_WORK_DIR")
    if work_root:
        Path(work_root).mkdir(parents=True, exist_ok=True)
        work_root = str(Path(work_root).resolve())
    work_dir = Path(mkdtemp(prefix="cloud-metrics-", dir=work_root))
    output_path = work_dir / "raw_metrics.csv"
    df.to_csv(output_path, index=False)

    print(f"Extracted {len(df)} metrics")
    return str(output_path)


def validate_data(**context):
    """Validate extracted data."""
    ti = context["ti"]
    file_path = ti.xcom_pull(task_ids="extract_metrics")

    df = pd.read_csv(file_path)

    checks = {
        "null_check": df.isnull().sum().sum() == 0,
        "range_check_cpu": (df["CPU_Usage"] >= 0).all() and (df["CPU_Usage"] <= 100).all(),
        "range_check_memory": (df["Memory_Usage"] >= 0).all() and (df["Memory_Usage"] <= 100).all(),
        "duplicate_check": df.duplicated().sum() == 0,
    }

    if not all(checks.values()):
        raise ValueError(f"Data validation failed: {checks}")

    print("Data validation passed")
    return file_path


def transform_features(**context):
    """Apply feature engineering."""
    ti = context["ti"]
    file_path = ti.xcom_pull(task_ids="validate_data")

    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df = df.sort_values("timestamp")
    df["cpu_rolling_mean"] = df["CPU_Usage"].rolling(window=3, min_periods=1).mean()
    df["cpu_rolling_std"] = df["CPU_Usage"].rolling(window=3, min_periods=1).std().fillna(0)

    output_path = Path(file_path).with_name("transformed_metrics.csv")
    df.to_csv(output_path, index=False)

    print(f"Transformed {len(df)} records")
    return str(output_path)


def run_predictions(**context):
    """Run batch predictions."""
    ti = context["ti"]
    file_path = ti.xcom_pull(task_ids="transform_features")

    df = pd.read_csv(file_path)
    api_url = "http://localhost:8000/predict/batch"
    payload = {"metrics": df.to_dict("records")}

    response = requests.post(api_url, json=payload)
    results = response.json()

    pd.DataFrame(results["results"]).to_csv(
        Path(file_path).with_name("predictions.csv"), index=False
    )

    print(f"Predicted {results['total']} records, found {results['anomalies_detected']} anomalies")
    return results


def store_results(**context):
    """Store results in database."""
    ti = context["ti"]
    ti.xcom_pull(task_ids="run_predictions")
    transformed_path = ti.xcom_pull(task_ids="transform_features")

    try:
        create_engine = import_module("sqlalchemy").create_engine
    except ModuleNotFoundError as exc:
        raise RuntimeError("sqlalchemy is required to store results") from exc

    engine = create_engine("postgresql://user:password@localhost:5432/anomaly_db")

    df_predictions = pd.read_csv(Path(transformed_path).with_name("predictions.csv"))
    df_predictions["pipeline_run"] = context["ds"]
    df_predictions.to_sql("predictions", engine, if_exists="append", index=False)

    print(f"Stored {len(df_predictions)} predictions in database")


def send_alerts(**context):
    """Send alerts for detected anomalies."""
    ti = context["ti"]
    results = ti.xcom_pull(task_ids="run_predictions")

    if results["anomalies_detected"] > 0:
        message = f"""
        🚨 Anomaly Alert!

        Pipeline Run: {context['ds']}
        Total Records: {results['total']}
        Anomalies Detected: {results['anomalies_detected']}

        Please check the dashboard for details.
        """

        slack_url = "https://hooks.slack.com/services/YOUR/WEBHOOK/URL"
        requests.post(slack_url, json={"text": message})

        print(f"Alert sent for {results['anomalies_detected']} anomalies")


extract_task = PythonOperator(task_id="extract_metrics", python_callable=extract_cloud_metrics, dag=dag)
validate_task = PythonOperator(task_id="validate_data", python_callable=validate_data, dag=dag)
transform_task = PythonOperator(task_id="transform_features", python_callable=transform_features, dag=dag)
predict_task = PythonOperator(task_id="run_predictions", python_callable=run_predictions, dag=dag)
store_task = PythonOperator(task_id="store_results", python_callable=store_results, dag=dag)
alert_task = PythonOperator(task_id="send_alerts", python_callable=send_alerts, dag=dag)

extract_task >> validate_task >> transform_task >> predict_task >> [store_task, alert_task]