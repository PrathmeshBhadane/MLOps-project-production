import os
import unittest
from src.data.ingestion import DataIngestion
from src.feature_store.feature_engineering import FeatureEngineer
from src.training.train import ModelTrainer
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.registry import ModelRegistryManager


class TestEvaluationLayer(unittest.TestCase):
    def setUp(self):
        self.ingestion = DataIngestion()
        self.engineer = FeatureEngineer()
        self.trainer = ModelTrainer()
        self.evaluator = ModelEvaluator()
        self.registry = ModelRegistryManager()

        # Prepare dataset
        train_df, test_df = self.ingestion.ingest_data()
        self.train_feat, self.test_feat = self.engineer.run_pipeline(train_df, test_df)
        self.model, self.metrics = self.trainer.train(self.train_feat, self.test_feat)

    def test_model_evaluator_initial_promotion(self):
        """Test initial model promotion when no baseline model exists."""
        res = self.evaluator.compare_models(self.model, baseline_model=None, test_df=self.test_feat)
        self.assertTrue(res["should_promote"])
        self.assertIn("candidate_metrics", res)

    def test_model_registry_lifecycle(self):
        """Test model registration in Staging and promotion to Production."""
        meta = self.registry.register_model_version(
            model_artifact_path="artifacts/models/model.joblib",
            metrics=self.metrics,
            params={"model_type": "gradient_boosting"},
        )
        self.assertEqual(meta["stage"], "Staging")
        version_str = meta["version"]

        # Promote to Production
        self.registry.promote_to_production(version_str)
        manifest = self.registry._load_manifest()
        self.assertEqual(manifest["current_production_version"], version_str)
        self.assertTrue(os.path.exists("artifacts/models/registry_manifest.json"))


if __name__ == "__main__":
    unittest.main()
