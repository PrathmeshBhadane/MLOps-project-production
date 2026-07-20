import os
import sys
import unittest
from src.utils.exception import MLOpsException
from src.utils.logger import get_logger
from src.utils.config import load_config, Config


class TestFoundation(unittest.TestCase):
    def test_custom_exception(self):
        """Test that MLOpsException correctly formats error messages with line number and file info."""
        try:
            raise ValueError("Simulated calculation error")
        except Exception as e:
            mlops_exc = MLOpsException(str(e), sys)
            self.assertIn("Simulated calculation error", str(mlops_exc))
            self.assertIn("test_foundation.py", str(mlops_exc))

    def test_logger_initialization(self):
        """Test logger initialization."""
        logger = get_logger("test_logger")
        logger.info("Foundation test log line")
        self.assertEqual(logger.name, "test_logger")

    def test_load_config(self):
        """Test loading configuration and default field parsing."""
        config = load_config("configs/config.yaml")
        self.assertIsInstance(config, Config)
        self.assertEqual(config.project.name, "production-mlops-platform")
        self.assertEqual(config.training.model_type, "lightgbm")
        self.assertEqual(config.serving.port, 8000)

    def test_config_env_override(self):
        """Test environment variable override for MLflow tracking URI."""
        os.environ["MLFLOW_TRACKING_URI"] = "http://custom-mlflow-server:5000"
        config = load_config("configs/config.yaml")
        self.assertEqual(config.experiment_tracking.mlflow_tracking_uri, "http://custom-mlflow-server:5000")


if __name__ == "__main__":
    unittest.main()

