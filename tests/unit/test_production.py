import os
import unittest
import yaml
import numpy as np
from src.data.ingestion import DataIngestion
from src.feature_store.feature_engineering import FeatureEngineer
from src.monitoring.drift import DriftDetector
from src.retraining.pipeline import AutomatedRetrainingPipeline


class TestProductionLayer(unittest.TestCase):
    def setUp(self):
        self.ingestion = DataIngestion()
        self.engineer = FeatureEngineer()
        self.detector = DriftDetector()
        self.retrainer = AutomatedRetrainingPipeline()

        train_df, test_df = self.ingestion.ingest_data()
        self.train_feat, self.test_feat = self.engineer.run_pipeline(train_df, test_df)

    def test_drift_detector_no_drift(self):
        """Test drift detector on identical distributions returns no drift."""
        is_drifted, report = self.detector.run_monitoring(self.train_feat, self.train_feat)
        self.assertFalse(is_drifted)
        self.assertEqual(report["drifted_features_count"], 0)
        self.assertTrue(os.path.exists("artifacts/reports/drift_report.json"))

    def test_drift_detector_with_shifted_data(self):
        """Test drift detector detects statistically significant shift when features are altered."""
        shifted_df = self.train_feat.copy()
        # Shift PCA feature distributions significantly
        for i in range(1, 20):
            shifted_df[f"V{i}"] += np.random.normal(loc=5.0, scale=2.0, size=len(shifted_df))

        is_drifted, report = self.detector.run_monitoring(self.train_feat, shifted_df)
        self.assertTrue(is_drifted)
        self.assertTrue(report["drift_share"] > 0.3)

    def test_automated_retraining_flow(self):
        """Test end-to-end automated retraining pipeline execution."""
        results = self.retrainer.run_retraining_flow(trigger_reason="drift_detected")
        self.assertEqual(results["status"], "success")
        self.assertIn("candidate_metrics", results)
        self.assertIn("evaluation", results)

    def test_k8s_manifests_valid_yaml(self):
        """Verify Kubernetes manifests exist and parse cleanly as valid YAML."""
        k8s_files = [
            "infrastructure/k8s/deployment.yaml",
            "infrastructure/k8s/service.yaml",
            "infrastructure/k8s/hpa.yaml",
        ]
        for filepath in k8s_files:
            self.assertTrue(os.path.exists(filepath))
            with open(filepath, "r", encoding="utf-8") as f:
                content = yaml.safe_load(f)
                self.assertIsInstance(content, dict)
                self.assertIn("kind", content)


if __name__ == "__main__":
    unittest.main()
