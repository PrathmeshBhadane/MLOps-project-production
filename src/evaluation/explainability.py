import json
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from src.utils.config import load_config, Config
from src.utils.exception import MLOpsException
from src.utils.logger import logger

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class ModelExplainabilityEngine:
    """
    Production Model Explainability & Interpretability Engine:
    Computes SHAP (SHapley Additive exPlanations) feature attribution values
    and tree feature importances for auditability and compliance.
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()
        self.reports_dir = Path("artifacts/reports")
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def explain_model(
        self, model: Any, X: pd.DataFrame, top_n: int = 10
    ) -> Dict[str, Any]:
        """
        Calculates global feature importance and SHAP feature attribution summary.
        """
        try:
            logger.info("Executing Model Explainability & Feature Attribution Analysis...")
            
            # 1. Standard Tree Feature Importances if available
            importances = {}
            if hasattr(model, "feature_importances_"):
                imp_values = model.feature_importances_
                cols = X.columns
                for col, val in zip(cols, imp_values):
                    importances[col] = float(val)

                # Sort by importance descending
                importances = dict(
                    sorted(importances.items(), key=lambda x: x[1], reverse=True)[:top_n]
                )

            # 2. SHAP Values if installed
            shap_summary = {}
            if SHAP_AVAILABLE and hasattr(model, "predict"):
                explainer = shap.Explainer(model, X)
                shap_values = explainer(X)
                mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
                for col, val in zip(X.columns, mean_abs_shap):
                    shap_summary[col] = float(val)

            report = {
                "model_type": model.__class__.__name__,
                "num_features_analyzed": len(X.columns),
                "top_feature_importances": importances,
                "shap_importance_summary": shap_summary,
            }

            report_path = self.reports_dir / "explainability_report.json"
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=4)

            logger.info(f"Saved model explainability report artifact to {report_path}")
            return report

        except Exception as e:
            raise MLOpsException(f"Error during Model Explainability calculation: {str(e)}")
