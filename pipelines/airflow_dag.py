"""Airflow 3 DAGs. Parsing does not import ML libraries, access data or train."""
from datetime import datetime, timedelta, timezone

from airflow.sdk import DAG
from airflow.providers.standard.operators.bash import BashOperator

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
COMMAND = "cd /app && exec /opt/ml-venv/bin/python -m pipelines.airflow_tasks "
COMMON = dict(start_date=START, catchup=False, max_active_runs=1,
              is_paused_upon_creation=True, default_args={"owner": "ml-team", "retries": 0})

with DAG(dag_id="cloud_candidate_training", schedule="0 2 * * 0",
         description="Validate labeled data, train and verify an isolated candidate", **COMMON) as training_dag:
    train = BashOperator(task_id="validate_and_train", bash_command=COMMAND + "train",
                         execution_timeout=timedelta(hours=1), do_xcom_push=True, skip_on_exit_code=None)
    # Pass the path as data through the environment, never interpolate into shell source.
    candidate_env = {"CANDIDATE_PATH": "{{ ti.xcom_pull(task_ids='validate_and_train') }}"}
    verify = BashOperator(task_id="verify_candidate", bash_command=COMMAND + "verify",
                          env=candidate_env, append_env=True, execution_timeout=timedelta(minutes=5),
                          do_xcom_push=False, skip_on_exit_code=None)
    track = BashOperator(task_id="track_candidate", bash_command=COMMAND + "track",
                         env=candidate_env, append_env=True, execution_timeout=timedelta(minutes=15),
                         do_xcom_push=False, skip_on_exit_code=None)
    train >> verify >> track

with DAG(dag_id="cloud_data_drift", schedule="0 * * * *",
         description="Monitor the last 24 hours of persisted predictions", **COMMON) as drift_dag:
    BashOperator(task_id="monitor_drift", bash_command=COMMAND + "drift",
                 execution_timeout=timedelta(minutes=10), do_xcom_push=False, skip_on_exit_code=None)
