import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import pandas as pd
from scipy.stats import ks_2samp
from src.utils.config import load_config, Config
from src.utils.exception import MLOpsException
from src.utils.logger import logger


class DriftDetector:
    """
    Production Statistical Data & Feature Drift Detector:
    Uses non-parametric two-sample Kolmogorov-Smirnov (KS) tests to calculate feature-level
    p-values and overall covariate shift between reference training data and live production data.
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()
        self.reports_dir = Path("artifacts/reports")
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.drift_threshold = self.config.monitoring.drift_share_threshold

    def calculate_ks_drift(
        self,
        ref_df: pd.DataFrame,
        current_df: pd.DataFrame,
        p_value_threshold: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Executes two-sample KS test across all numerical columns.
        """
        try:
            logger.info("Executing Statistical Feature Drift Analysis...")
            feature_cols = [
                c
                for c in ref_df.columns
                if c in current_df.columns and c != self.config.training.target_column
            ]

            drifted_features = []
            feature_metrics = {}

            for col in feature_cols:
                ref_vals = ref_df[col].dropna()
                curr_vals = current_df[col].dropna()

                if len(ref_vals) == 0 or len(curr_vals) == 0:
                    continue

                stat, p_val = ks_2samp(ref_vals, curr_vals)
                is_feature_drifted = bool(p_val < p_value_threshold)

                feature_metrics[col] = {
                    "ks_statistic": float(stat),
                    "p_value": float(p_val),
                    "drift_detected": is_feature_drifted,
                }

                if is_feature_drifted:
                    drifted_features.append(col)

            drift_share = len(drifted_features) / max(len(feature_cols), 1)
            is_dataset_drifted = bool(drift_share >= self.drift_threshold)

            report = {
                "is_drift_detected": is_dataset_drifted,
                "drift_share": float(drift_share),
                "threshold": float(self.drift_threshold),
                "total_features_evaluated": len(feature_cols),
                "drifted_features_count": len(drifted_features),
                "drifted_features": drifted_features,
                "feature_metrics": feature_metrics,
            }

            logger.info(
                f"Drift Analysis completed -> Dataset Drifted: [{is_dataset_drifted}], "
                f"Drift Share: {drift_share:.2%} (Drifted {len(drifted_features)}/{len(feature_cols)} features)"
            )
            return report

        except Exception as e:
            raise MLOpsException(f"Error during Data Drift calculation: {str(e)}")

    def run_monitoring(
        self, ref_df: pd.DataFrame, current_df: pd.DataFrame
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Runs drift detection and exports report to artifacts/reports/drift_report.json.
        """
        try:
            report = self.calculate_ks_drift(ref_df, current_df)
            report_path = self.reports_dir / "drift_report.json"

            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=4)

            logger.info(f"Saved drift detection report artifact to {report_path}")
            return report["is_drift_detected"], report

        except Exception as e:
            raise MLOpsException(f"Error during Drift Monitoring execution: {str(e)}")
