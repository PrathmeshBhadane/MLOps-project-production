import os
from pathlib import Path
from typing import Any, Dict, List
import yaml
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from src.utils.exception import MLOpsException
from src.utils.logger import logger

# Load environment variables from .env file if available
load_dotenv()


class ProjectConfig(BaseModel):
    name: str = "production-mlops-platform"
    version: str = "0.1.0"
    environment: str = "development"


class PathsConfig(BaseModel):
    artifacts_dir: str = "artifacts"
    logs_dir: str = "logs"
    data_dir: str = "data"
    raw_data_path: str = "data/raw/creditcard.csv"
    processed_data_dir: str = "data/processed"
    models_dir: str = "artifacts/models"


class DataIngestionConfig(BaseModel):
    source_url: str = ""
    test_size: float = 0.2
    random_state: int = 42


class DataValidationConfig(BaseModel):
    max_missing_pct: float = 0.05
    expected_columns: List[str] = Field(default_factory=list)


class FeatureStoreConfig(BaseModel):
    repo_path: str = "feature_store"
    entity_name: str = "transaction_id"


class HyperparameterConfig(BaseModel):
    n_trials: int = 20
    timeout: int = 300
    metric: str = "f1_weighted"


class TrainingConfig(BaseModel):
    target_column: str = "Class"
    model_type: str = "lightgbm"
    hyperparameter_tuning: HyperparameterConfig = Field(default_factory=HyperparameterConfig)


class ExperimentTrackingConfig(BaseModel):
    mlflow_tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "credit-fraud-detection"


class ServingConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    model_name: str = "fraud_detector"


class MonitoringConfig(BaseModel):
    drift_share_threshold: float = 0.3


class Config(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data_ingestion: DataIngestionConfig = Field(default_factory=DataIngestionConfig)
    data_validation: DataValidationConfig = Field(default_factory=DataValidationConfig)
    feature_store: FeatureStoreConfig = Field(default_factory=FeatureStoreConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    experiment_tracking: ExperimentTrackingConfig = Field(
        default_factory=ExperimentTrackingConfig
    )
    serving: ServingConfig = Field(default_factory=ServingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)


def load_config(config_path: str = "configs/config.yaml") -> Config:
    """
    Loads configuration settings from YAML and validates them against Pydantic models.
    Supports environment variable overrides for critical infrastructure URIs.
    """
    try:
        path = Path(config_path)
        if not path.exists():
            logger.warning(f"Config file at {config_path} not found. Using default configurations.")
            raw_config: Dict[str, Any] = {}
        else:
            with open(path, "r", encoding="utf-8") as f:
                raw_config = yaml.safe_load(f) or {}

        # Allow environment variables to override sensitive config fields
        if os.getenv("MLFLOW_TRACKING_URI"):
            raw_config.setdefault("experiment_tracking", {})[
                "mlflow_tracking_uri"
            ] = os.getenv("MLFLOW_TRACKING_URI")

        if os.getenv("APP_ENV"):
            raw_config.setdefault("project", {})["environment"] = os.getenv("APP_ENV")

        config = Config(**raw_config)
        logger.info(f"Loaded platform configuration successfully for env [{config.project.environment}]")
        return config
    except Exception as e:
        raise MLOpsException(f"Failed to load platform configuration: {str(e)}")
