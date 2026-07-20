from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from src.utils.config import load_config, Config
from src.utils.exception import MLOpsException
from src.utils.logger import logger


class ModelTrainer:
    """
    Production Model Training Engine:
    Handles model instantiation, fitting on training features,
    comprehensive metric evaluation, and artifact serialization.
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()
        self.models_dir = Path(self.config.paths.models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.target_col = self.config.training.target_column

    def get_model(self, params: Optional[Dict[str, Any]] = None) -> Any:
        """
        Instantiates model based on config specs (RandomForest or GradientBoosting).
        """
        params = params or {}
        model_type = self.config.training.model_type.lower()

        if model_type in ["rf", "random_forest"]:
            return RandomForestClassifier(
                n_estimators=params.get("n_estimators", 100),
                max_depth=params.get("max_depth", 10),
                random_state=self.config.data_ingestion.random_state,
                class_weight="balanced",
            )
        else:
            return GradientBoostingClassifier(
                n_estimators=params.get("n_estimators", 100),
                learning_rate=params.get("learning_rate", 0.1),
                max_depth=params.get("max_depth", 5),
                random_state=self.config.data_ingestion.random_state,
            )

    def evaluate_model(
        self, model: Any, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Computes evaluation metrics: ROC-AUC, F1-Score, Precision, Recall, Confusion Matrix.
        """
        y_pred = model.predict(X_test)
        y_prob = (
            model.predict_proba(X_test)[:, 1]
            if hasattr(model, "predict_proba")
            else y_pred
        )

        cm = confusion_matrix(y_test, y_pred)
        metrics = {
            "roc_auc": float(roc_auc_score(y_test, y_prob)),
            "f1_score": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
            "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
            "confusion_matrix": cm.tolist(),
        }
        return metrics

    def train(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        hyperparams: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Executes model training pipeline, evaluates metrics, and saves model artifact.
        """
        try:
            logger.info("Starting Model Training Pipeline...")
            
            # Prepare feature matrices & target vectors
            feature_cols = [c for c in train_df.columns if c != self.target_col]
            X_train = train_df[feature_cols]
            y_train = train_df[self.target_col]

            X_test = test_df[feature_cols]
            y_test = test_df[self.target_col]

            model = self.get_model(hyperparams)
            logger.info(f"Fitting model [{model.__class__.__name__}] on {len(X_train)} samples...")
            model.fit(X_train, y_train)

            metrics = self.evaluate_model(model, X_test, y_test)
            logger.info(
                f"Model evaluation completed -> ROC-AUC: {metrics['roc_auc']:.4f}, "
                f"F1-Score: {metrics['f1_score']:.4f}"
            )

            # Serialize model artifact
            model_path = self.models_dir / "model.joblib"
            joblib.dump(model, model_path)
            logger.info(f"Saved trained model artifact to {model_path}")

            return model, metrics

        except Exception as e:
            raise MLOpsException(f"Error during Model Training: {str(e)}")
