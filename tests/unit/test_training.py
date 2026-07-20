import os
import unittest
from src.data.ingestion import DataIngestion
from src.feature_store.feature_engineering import FeatureEngineer
from src.training.train import ModelTrainer
from src.training.hpo import HyperparameterTuner
from src.training.tracking import ExperimentTracker


class TestTrainingLayer(unittest.TestCase):
    def setUp(self):
        self.ingestion = DataIngestion()
        self.engineer = FeatureEngineer()
        self.trainer = ModelTrainer()
        self.tuner = HyperparameterTuner()
        self.tracker = ExperimentTracker()

        # Prepare engineered dataset
        train_df, test_df = self.ingestion.ingest_data()
        self.train_feat, self.test_feat = self.engineer.run_pipeline(train_df, test_df)

    def test_model_training(self):
        """Test model training, metric computation, and model artifact joblib serialization."""
        model, metrics = self.trainer.train(self.train_feat, self.test_feat)
        self.assertIsNotNone(model)
        self.assertIn("roc_auc", metrics)
        self.assertIn("f1_score", metrics)
        self.assertIn("confusion_matrix", metrics)
        self.assertTrue(metrics["roc_auc"] >= 0.0)
        self.assertTrue(os.path.exists("artifacts/models/model.joblib"))

    def test_hyperparameter_optimization(self):
        """Test Optuna hyperparameter optimization study."""
        best_params, best_score = self.tuner.optimize(self.train_feat, n_trials=2)
        self.assertIsInstance(best_params, dict)
        self.assertIn("n_estimators", best_params)
        self.assertTrue(best_score >= 0.0)

    def test_experiment_tracking(self):
        """Test MLflow experiment logging."""
        params = {"n_estimators": 50, "max_depth": 5}
        metrics = {"roc_auc": 0.95, "f1_score": 0.92}
        run_id = self.tracker.log_experiment(
            run_name="unit_test_run",
            params=params,
            metrics=metrics,
            model_artifact_path="artifacts/models/model.joblib",
        )
        self.assertIsNotNone(run_id)


if __name__ == "__main__":
    unittest.main()
