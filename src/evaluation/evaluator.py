from typing import Dict, Any, Optional
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from src.utils.config import load_config, Config
from src.utils.exception import MLOpsException
from src.utils.logger import logger


class ModelEvaluator:
    """
    Production Model Evaluator:
    Executes Champion vs Challenger benchmark comparisons to decide
    whether candidate models qualify for production deployment.
    """

    def __init__(self, config: Optional[Config] = None, min_roc_auc_gain: float = 0.005):
        self.config = config or load_config()
        self.min_roc_auc_gain = min_roc_auc_gain
        self.target_col = self.config.training.target_column

    def compare_models(
        self,
        candidate_model: Any,
        baseline_model: Optional[Any],
        test_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Compares candidate (challenger) model against current baseline (champion) model.
        Returns promotion decision and metric comparison.
        """
        try:
            logger.info("Executing Champion vs Challenger Model Comparison...")
            feature_cols = [c for c in test_df.columns if c != self.target_col]
            X_test = test_df[feature_cols]
            y_test = test_df[self.target_col]

            # Candidate Model Metrics
            cand_probs = candidate_model.predict_proba(X_test)[:, 1]
            cand_preds = candidate_model.predict(X_test)
            cand_roc_auc = float(roc_auc_score(y_test, cand_probs))
            cand_f1 = float(f1_score(y_test, cand_preds, average="weighted", zero_division=0))

            comparison_result: Dict[str, Any] = {
                "candidate_metrics": {"roc_auc": cand_roc_auc, "f1_score": cand_f1},
                "baseline_metrics": None,
                "roc_auc_delta": cand_roc_auc,
                "should_promote": True,
                "reason": "Initial deployment - no baseline champion model present.",
            }

            if baseline_model is not None:
                base_probs = baseline_model.predict_proba(X_test)[:, 1]
                base_preds = baseline_model.predict(X_test)
                base_roc_auc = float(roc_auc_score(y_test, base_probs))
                base_f1 = float(f1_score(y_test, base_preds, average="weighted", zero_division=0))

                roc_auc_delta = cand_roc_auc - base_roc_auc
                comparison_result["baseline_metrics"] = {"roc_auc": base_roc_auc, "f1_score": base_f1}
                comparison_result["roc_auc_delta"] = roc_auc_delta

                if roc_auc_delta >= self.min_roc_auc_gain:
                    comparison_result["should_promote"] = True
                    comparison_result["reason"] = (
                        f"Candidate outperformed baseline champion by {roc_auc_delta:+.4f} ROC-AUC "
                        f"(Threshold: >={self.min_roc_auc_gain})."
                    )
                else:
                    comparison_result["should_promote"] = False
                    comparison_result["reason"] = (
                        f"Candidate failed to meet minimum ROC-AUC gain threshold. "
                        f"Delta: {roc_auc_delta:+.4f}, Required: >={self.min_roc_auc_gain}."
                    )

            logger.info(
                f"Model evaluation completed -> Should Promote: [{comparison_result['should_promote']}]. "
                f"Reason: {comparison_result['reason']}"
            )
            return comparison_result

        except Exception as e:
            raise MLOpsException(f"Error during Model Evaluation comparison: {str(e)}")
