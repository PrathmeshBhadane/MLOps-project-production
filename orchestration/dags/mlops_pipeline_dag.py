"""
Apache Airflow DAG Definition for Automated End-to-End MLOps Platform Pipeline.
Orchestrates: Data Ingestion -> Data Validation -> Feature Store Sync -> Training & Optuna HPO -> Evaluation & Promotion -> Drift Monitoring.
"""
from datetime import datetime, timedelta

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
    AIRFLOW_AVAILABLE = True
except ImportError:
    AIRFLOW_AVAILABLE = False


def task_ingest_data():
    from src.data.ingestion import DataIngestion
    ingest = DataIngestion()
    ingest.ingest_data()


def task_validate_data():
    from src.data.ingestion import DataIngestion
    from src.data.validation import DataValidator
    ingest = DataIngestion()
    tr, te = ingest.ingest_data()
    validator = DataValidator()
    validator.run_validation(tr, dataset_name="airflow_train")


def task_feature_engineering():
    from src.data.ingestion import DataIngestion
    from src.feature_store.feature_engineering import FeatureEngineer
    ingest = DataIngestion()
    tr, te = ingest.ingest_data()
    engineer = FeatureEngineer()
    engineer.run_pipeline(tr, te)


def task_retrain_and_promote():
    from src.retraining.pipeline import AutomatedRetrainingPipeline
    retrainer = AutomatedRetrainingPipeline()
    retrainer.run_retraining_flow(trigger_reason="airflow_scheduled_dag")


default_args = {
    "owner": "mlops_team",
    "depends_on_past": False,
    "start_date": datetime(2026, 1, 1),
    "email": ["alerts@mlops-platform.com"],
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

if AIRFLOW_AVAILABLE:
    dag = DAG(
        "mlops_end_to_end_pipeline",
        default_args=default_args,
        description="Production MLOps End-to-End Automated Pipeline DAG",
        schedule_interval="0 0 * * 0",  # Every Sunday at midnight
        catchup=False,
    )

    ingest_op = PythonOperator(
        task_id="ingest_data",
        python_callable=task_ingest_data,
        dag=dag,
    )

    validate_op = PythonOperator(
        task_id="validate_data",
        python_callable=task_validate_data,
        dag=dag,
    )

    feature_op = PythonOperator(
        task_id="feature_engineering",
        python_callable=task_feature_engineering,
        dag=dag,
    )

    retrain_op = PythonOperator(
        task_id="retrain_and_promote",
        python_callable=task_retrain_and_promote,
        dag=dag,
    )

    ingest_op >> validate_op >> feature_op >> retrain_op
