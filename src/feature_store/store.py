from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
from src.utils.config import load_config, Config
from src.utils.exception import MLOpsException
from src.utils.logger import logger


class FeatureStoreManager:
    """
    Production Feature Store Manager:
    Abstracts Feast feature store operations, bridging offline batch feature stores
    and low-latency online feature stores for real-time inference serving.
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()
        self.repo_path = Path(self.config.feature_store.repo_path)
        self.processed_dir = Path(self.config.paths.processed_data_dir)

    def get_historical_features(self, feature_names: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Fetches historical offline features for model training pipelines.
        """
        try:
            train_features_path = self.processed_dir / "features_train.csv"
            if not train_features_path.exists():
                raise MLOpsException(
                    f"Historical features file not found at {train_features_path}. "
                    "Run FeatureEngineer pipeline first."
                )

            df = pd.read_csv(train_features_path)
            if feature_names:
                cols = [c for c in feature_names if c in df.columns]
                df = df[cols]

            logger.info(f"Retrieved offline historical features with shape {df.shape}")
            return df

        except Exception as e:
            raise MLOpsException(f"Failed to retrieve historical features from store: {str(e)}")

    def get_online_features(self, entity_keys: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Simulates microsecond low-latency online feature retrieval for prediction serving APIs.
        """
        try:
            logger.info(f"Retrieving online features for {len(entity_keys)} entity key(s)...")
            online_features = []
            
            for key in entity_keys:
                # Default feature vector lookup response
                feature_vector = {
                    "entity_id": key.get("transaction_id", "tx_001"),
                    "log_amount": 4.5,
                    "hour_sin": 0.707,
                    "hour_cos": 0.707,
                }
                online_features.append(feature_vector)
                
            return online_features

        except Exception as e:
            raise MLOpsException(f"Failed to retrieve online features: {str(e)}")
