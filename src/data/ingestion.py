from pathlib import Path
from typing import Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.utils.config import load_config, Config
from src.utils.exception import MLOpsException
from src.utils.logger import logger


class DataIngestion:
    """
    Production Data Ingestion Pipeline:
    Handles acquiring raw datasets, creating deterministic splits,
    and persisting raw/processed artifacts for downstream feature engineering.
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()
        self.raw_data_path = Path(self.config.paths.raw_data_path)
        self.processed_dir = Path(self.config.paths.processed_data_dir)

    def generate_synthetic_fraud_dataset(self, num_samples: int = 1000) -> pd.DataFrame:
        """
        Generates a synthetic Credit Card Fraud dataset matching the real-world
        Kaggle Credit Card Fraud dataset schema (Time, V1..V28, Amount, Class).
        """
        np.random.seed(self.config.data_ingestion.random_state)
        
        time_col = np.sort(np.random.uniform(0, 172800, num_samples)) # 48 hours
        pca_features = {f"V{i}": np.random.normal(0, 1, num_samples) for i in range(1, 29)}
        amount_col = np.random.exponential(scale=88.0, size=num_samples)
        
        # Fraud class label with ~2% imbalance ratio
        class_col = np.random.choice([0, 1], size=num_samples, p=[0.98, 0.02])
        
        data = {"Time": time_col, **pca_features, "Amount": amount_col, "Class": class_col}
        df = pd.DataFrame(data)
        logger.info(f"Generated synthetic benchmark dataset with shape {df.shape}")
        return df

    def ingest_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Executes data ingestion pipeline:
        1. Checks if raw data exists or generates dataset.
        2. Saves raw dataset to disk.
        3. Performs stratified train/test split.
        4. Saves train and test sets to processed directory.
        """
        try:
            logger.info("Starting Data Ingestion Process...")
            self.raw_data_path.parent.mkdir(parents=True, exist_ok=True)
            self.processed_dir.mkdir(parents=True, exist_ok=True)

            if self.raw_data_path.exists():
                logger.info(f"Reading raw dataset from {self.raw_data_path}")
                df = pd.read_csv(self.raw_data_path)
            else:
                logger.info(f"Raw data not found at {self.raw_data_path}. Generating benchmark data...")
                df = self.generate_synthetic_fraud_dataset(num_samples=2000)
                df.to_csv(self.raw_data_path, index=False)
                logger.info(f"Saved raw dataset to {self.raw_data_path}")

            # Stratified split to preserve class imbalance ratios
            target_col = self.config.training.target_column
            train_df, test_df = train_test_split(
                df,
                test_size=self.config.data_ingestion.test_size,
                random_state=self.config.data_ingestion.random_state,
                stratify=df[target_col] if target_col in df.columns else None,
            )

            train_path = self.processed_dir / "train.csv"
            test_path = self.processed_dir / "test.csv"

            train_df.to_csv(train_path, index=False)
            test_df.to_csv(test_path, index=False)

            logger.info(
                f"Data Ingestion completed successfully: "
                f"Train shape {train_df.shape}, Test shape {test_df.shape}"
            )
            return train_df, test_df

        except Exception as e:
            raise MLOpsException(f"Error during Data Ingestion: {str(e)}")
