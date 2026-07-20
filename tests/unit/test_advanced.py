import os
import unittest
from src.data.ingestion import DataIngestion
from src.feature_store.feature_engineering import FeatureEngineer
from src.training.train import ModelTrainer
from src.evaluation.explainability import ModelExplainabilityEngine
from src.monitoring.prometheus_exporter import record_prediction, record_drift_share
from src.cli import run_cli


class TestAdvancedExtensions(unittest.TestCase):
    def setUp(self):
        self.ingestion = DataIngestion()
        self.engineer = FeatureEngineer()
        self.trainer = ModelTrainer()
        self.explainer = ModelExplainabilityEngine()

        train_df, test_df = self.ingestion.ingest_data()
        self.train_feat, self.test_feat = self.engineer.run_pipeline(train_df, test_df)
        self.model, _ = self.trainer.train(self.train_feat, self.test_feat)

    def test_model_explainability(self):
        """Test SHAP & tree feature importance calculation."""
        feature_cols = [c for c in self.test_feat.columns if c != "Class"]
        X_test = self.test_feat[feature_cols]
        report = self.explainer.explain_model(self.model, X_test)

        self.assertIn("top_feature_importances", report)
        self.assertTrue(os.path.exists("artifacts/reports/explainability_report.json"))

    def test_prometheus_telemetry_recording(self):
        """Test recording metrics in Prometheus telemetry exporter."""
        record_prediction(endpoint="/predict", status_code=200, duration_sec=0.015, is_fraud=False)
        record_drift_share(0.15)

    def test_cli_execution_help(self):
        """Test CLI orchestrator help menu execution."""
        try:
            run_cli(["--help"])
        except SystemExit as e:
            self.assertEqual(e.code, 0)

    def test_airflow_dag_import(self):
        """Verify Airflow DAG module imports cleanly."""
        from orchestration.dags.mlops_pipeline_dag import default_args
        self.assertEqual(default_args["owner"], "mlops_team")


if __name__ == "__main__":
    unittest.main()
