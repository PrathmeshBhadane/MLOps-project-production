import json
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
from src.utils.config import load_config, Config
from src.utils.exception import MLOpsException
from src.utils.logger import logger


class DataValidator:
    """
    Production Data Quality & Schema Validation Engine.
    Enforces data contract expectations, checks column presence, missingness thresholds,
    and exports machine-readable validation reports.
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()
        self.report_dir = Path("artifacts/reports")
        self.report_dir.mkdir(parents=True, exist_ok=True)

    def validate_schema(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Validates data schema, column presence, missing data percentages, and data shape.
        """
        logger.info("Executing Data Schema & Quality Validation...")
        results = {
            "is_valid": True,
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "missing_values_summary": {},
            "missing_column_checks": {},
            "errors": [],
        }

        # 1. Missing values check
        missing_pcts = df.isnull().mean().to_dict()
        max_allowed_missing = self.config.data_validation.max_missing_pct

        for col, pct in missing_pcts.items():
            results["missing_values_summary"][col] = float(pct)
            if pct > max_allowed_missing:
                results["is_valid"] = False
                err_msg = (
                    f"Column [{col}] missing ratio ({pct:.2%}) exceeds "
                    f"threshold ({max_allowed_missing:.2%})"
                )
                results["errors"].append(err_msg)
                logger.error(err_msg)

        # 2. Expected columns check if specified
        expected_cols = self.config.data_validation.expected_columns
        if expected_cols:
            missing_expected = [c for c in expected_cols if c not in df.columns]
            if missing_expected:
                results["is_valid"] = False
                err_msg = f"Missing required columns in dataset: {missing_expected}"
                results["errors"].append(err_msg)
                logger.error(err_msg)

        # 3. Target column check
        target_col = self.config.training.target_column
        if target_col in df.columns:
            class_counts = df[target_col].value_counts().to_dict()
            results["target_distribution"] = {str(k): int(v) for k, v in class_counts.items()}
        else:
            results["errors"].append(f"Target column [{target_col}] not found in dataset.")

        return results

    def run_validation(self, df: pd.DataFrame, dataset_name: str = "raw") -> bool:
        """
        Runs full data validation and saves JSON report artifact.
        """
        try:
            report = self.validate_schema(df)
            report_path = self.report_dir / f"data_validation_{dataset_name}.json"

            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=4)

            logger.info(f"Saved validation report to {report_path}")

            if not report["is_valid"]:
                raise MLOpsException(
                    f"Data validation failed for dataset [{dataset_name}]. Errors: {report['errors']}"
                )

            logger.info(f"Data validation PASSED for dataset [{dataset_name}]!")
            return True

        except Exception as e:
            if isinstance(e, MLOpsException):
                raise e
            raise MLOpsException(f"Error during Data Validation: {str(e)}")
