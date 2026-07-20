import os
import unittest
import pandas as pd
from src.data.ingestion import DataIngestion
from src.data.validation import DataValidator
from src.utils.exception import MLOpsException


class TestDataLayer(unittest.TestCase):
    def setUp(self):
        self.ingestion = DataIngestion()
        self.validator = DataValidator()

    def test_data_ingestion_run(self):
        """Test dataset ingestion, creation of raw and train/test processed files."""
        train_df, test_df = self.ingestion.ingest_data()
        self.assertIsInstance(train_df, pd.DataFrame)
        self.assertIsInstance(test_df, pd.DataFrame)
        self.assertTrue(len(train_df) > 0)
        self.assertTrue(len(test_df) > 0)
        self.assertTrue(os.path.exists("data/raw/creditcard.csv"))
        self.assertTrue(os.path.exists("data/processed/train.csv"))
        self.assertTrue(os.path.exists("data/processed/test.csv"))

    def test_data_validation_success(self):
        """Test data validation on valid synthetic dataframe."""
        df = self.ingestion.generate_synthetic_fraud_dataset(num_samples=100)
        is_valid = self.validator.run_validation(df, dataset_name="unit_test")
        self.assertTrue(is_valid)
        self.assertTrue(os.path.exists("artifacts/reports/data_validation_unit_test.json"))

    def test_data_validation_failure_on_missing(self):
        """Test that data validation raises MLOpsException when missing values exceed threshold."""
        df = self.ingestion.generate_synthetic_fraud_dataset(num_samples=100)
        # Inject 20% nulls in column V1 to trigger failure threshold (max_missing_pct=0.05)
        df.loc[0:20, "V1"] = None
        
        with self.assertRaises(MLOpsException):
            self.validator.run_validation(df, dataset_name="unit_test_corrupt")


if __name__ == "__main__":
    unittest.main()
