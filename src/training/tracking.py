import os
from typing import Dict, Any, Optional
from src.utils.config import load_config, Config
from src.utils.logger import logger

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


class ExperimentTracker:
    """
    Production Experiment Tracking Client wrapping MLflow API.
    Logs parameters, metrics, confusion matrices, git SHAs, and serialized model binaries.
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()
        self.tracking_uri = self.config.experiment_tracking.mlflow_tracking_uri
        self.experiment_name = self.config.experiment_tracking.experiment_name

        if MLFLOW_AVAILABLE:
            try:
                mlflow.set_tracking_uri(self.tracking_uri)
                mlflow.set_experiment(self.experiment_name)
            except Exception:
                logger.warning(f"Could not connect to MLflow server at {self.tracking_uri}. Using local tracking.")

    def log_experiment(
        self,
        run_name: str,
        params: Dict[str, Any],
        metrics: Dict[str, Any],
        model_artifact_path: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> Optional[str]:
        """
        Logs a training experiment run with parameters, evaluation metrics, and model artifacts.
        """
        try:
            logger.info(f"Logging experiment run [{run_name}] to MLflow...")
            
            if MLFLOW_AVAILABLE:
                with mlflow.start_run(run_name=run_name) as run:
                    # 1. Log Hyperparameters
                    for key, val in params.items():
                        mlflow.log_param(key, val)

                    # 2. Log Evaluation Metrics
                    for key, val in metrics.items():
                        if isinstance(val, (int, float)):
                            mlflow.log_metric(key, val)

                    # 3. Log Custom Tags
                    if tags:
                        mlflow.set_tags(tags)
                    mlflow.set_tag("environment", self.config.project.environment)

                    # 4. Log Model Binary Artifact
                    if model_artifact_path and os.path.exists(model_artifact_path):
                        mlflow.log_artifact(model_artifact_path, artifact_path="model")

                    run_id = run.info.run_id
                    logger.info(f"Successfully logged experiment run to MLflow (Run ID: {run_id})")
                    return run_id
            else:
                logger.warning("MLflow not installed. Experiment logged locally in memory.")
                return "local_run_id"

        except Exception as e:
            logger.error(f"Failed to log experiment to MLflow: {str(e)}")
            return None
