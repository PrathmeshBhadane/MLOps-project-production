from pathlib import Path
from typing import Tuple, Optional
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from src.utils.config import load_config, Config
from src.utils.exception import MLOpsException
from src.utils.logger import logger


class FeatureEngineer:
    """
    Production Feature Engineering Pipeline:
    Transforms raw tabular data into robust model features, applying log transforms,
    cyclical time-of-day encodings, and feature standardizations while ensuring zero data leakage.
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()
        self.scaler = StandardScaler()

    def transform_features(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """
        Applies mathematical feature transformations:
        1. Log transform of transaction Amount (log_amount = log1p(Amount)).
        2. Cyclical time-of-day encoding from Time seconds (hour_sin, hour_cos).
        3. Feature scaling across PCA numerical columns (V1..V28).
        """
        try:
            logger.info(f"Transforming features (is_train={is_train})...")
            df_out = df.copy()

            # 1. Log Amount Transformation
            if "Amount" in df_out.columns:
                df_out["log_amount"] = np.log1p(np.maximum(df_out["Amount"], 0))

            # 2. Cyclical Time Encodings (86,400 seconds in 24 hours)
            if "Time" in df_out.columns:
                seconds_in_day = 86400.0
                day_time = df_out["Time"] % seconds_in_day
                df_out["hour_sin"] = np.sin(2 * np.pi * day_time / seconds_in_day)
                df_out["hour_cos"] = np.cos(2 * np.pi * day_time / seconds_in_day)

            # 3. PCA Features Standardization
            pca_cols = [f"V{i}" for i in range(1, 29) if f"V{i}" in df_out.columns]
            if pca_cols:
                scaler_path = Path(self.config.paths.models_dir) / "scaler.joblib"
                if is_train:
                    df_out[pca_cols] = self.scaler.fit_transform(df_out[pca_cols])
                    scaler_path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(self.scaler, scaler_path)
                else:
                    if not hasattr(self.scaler, "mean_"):
                        if scaler_path.exists():
                            self.scaler = joblib.load(scaler_path)
                            df_out[pca_cols] = self.scaler.transform(df_out[pca_cols])
                        else:
                            # Fit transform if no pre-fitted scaler exists
                            df_out[pca_cols] = self.scaler.fit_transform(df_out[pca_cols])
                    else:
                        df_out[pca_cols] = self.scaler.transform(df_out[pca_cols])

            logger.info(f"Feature transformation completed. Output shape: {df_out.shape}")
            return df_out

        except Exception as e:
            raise MLOpsException(f"Error during Feature Engineering transformation: {str(e)}")

    def run_pipeline(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Executes feature engineering on train and test data, persisting output artifacts.
        """
        try:
            logger.info("Executing Feature Engineering Pipeline...")
            train_feat = self.transform_features(train_df, is_train=True)
            test_feat = self.transform_features(test_df, is_train=False)

            processed_dir = Path(self.config.paths.processed_data_dir)
            processed_dir.mkdir(parents=True, exist_ok=True)

            train_path = processed_dir / "features_train.csv"
            test_path = processed_dir / "features_test.csv"

            train_feat.to_csv(train_path, index=False)
            test_feat.to_csv(test_path, index=False)

            logger.info(
                f"Feature engineering pipeline completed. Saved artifacts to {train_path} and {test_path}"
            )
            return train_feat, test_feat

        except Exception as e:
            raise MLOpsException(f"Error during Feature Engineering pipeline execution: {str(e)}")
