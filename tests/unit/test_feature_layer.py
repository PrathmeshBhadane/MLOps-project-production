import os
import unittest
import pandas as pd
from src.data.ingestion import DataIngestion
from src.feature_store.feature_engineering import FeatureEngineer
from src.feature_store.store import FeatureStoreManager


class TestFeatureLayer(unittest.TestCase):
    def setUp(self):
        self.ingestion = DataIngestion()
        self.engineer = FeatureEngineer()
        self.store_manager = FeatureStoreManager()

    def test_feature_engineering_pipeline(self):
        """Test feature engineering transformations (log amount, hour sin/cos)."""
        train_df, test_df = self.ingestion.ingest_data()
        train_feat, test_feat = self.engineer.run_pipeline(train_df, test_df)

        self.assertIn("log_amount", train_feat.columns)
        self.assertIn("hour_sin", train_feat.columns)
        self.assertIn("hour_cos", train_feat.columns)

        # Check values bounds
        self.assertTrue((train_feat["hour_sin"] >= -1.0).all() and (train_feat["hour_sin"] <= 1.0).all())
        self.assertTrue((train_feat["hour_cos"] >= -1.0).all() and (train_feat["hour_cos"] <= 1.0).all())

        self.assertTrue(os.path.exists("data/processed/features_train.csv"))
        self.assertTrue(os.path.exists("data/processed/features_test.csv"))

    def test_feature_store_historical_retrieval(self):
        """Test retrieving historical offline features from FeatureStoreManager."""
        train_df, test_df = self.ingestion.ingest_data()
        self.engineer.run_pipeline(train_df, test_df)

        df = self.store_manager.get_historical_features(feature_names=["log_amount", "hour_sin", "Class"])
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("log_amount", df.columns)
        self.assertIn("hour_sin", df.columns)
        self.assertIn("Class", df.columns)

    def test_feature_store_online_retrieval(self):
        """Test retrieving online feature vectors for real-time serving."""
        keys = [{"transaction_id": "tx_1001"}, {"transaction_id": "tx_1002"}]
        online_feats = self.store_manager.get_online_features(keys)
        self.assertEqual(len(online_feats), 2)
        self.assertEqual(online_feats[0]["entity_id"], "tx_1001")
        self.assertIn("log_amount", online_feats[0])


if __name__ == "__main__":
    unittest.main()
