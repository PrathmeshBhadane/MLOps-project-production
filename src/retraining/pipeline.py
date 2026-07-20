from typing import Dict, Any, Optional
from src.utils.config import load_config, Config
from src.utils.exception import MLOpsException
from src.utils.logger import logger
from src.data.ingestion import DataIngestion
from src.data.validation import DataValidator
from src.feature_store.feature_engineering import FeatureEngineer
from src.training.hpo import HyperparameterTuner
from src.training.train import ModelTrainer
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.registry import ModelRegistryManager


class AutomatedRetrainingPipeline:
    """
    Production Automated Retraining Pipeline:
    Orchestrates the entire platform workflow from raw data ingestion to
    production model promotion and registry manifest updates.
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()
        self.ingestion = DataIngestion(self.config)
        self.validator = DataValidator(self.config)
        self.engineer = FeatureEngineer(self.config)
        self.tuner = HyperparameterTuner(self.config)
        self.trainer = ModelTrainer(self.config)
        self.evaluator = ModelEvaluator(self.config)
        self.registry = ModelRegistryManager(self.config)

    def run_retraining_flow(
        self, trigger_reason: str = "scheduled"
    ) -> Dict[str, Any]:
        """
        Executes end-to-end retraining pipeline:
        1. Ingest raw data & split
        2. Validate data quality contracts
        3. Feature engineering & scaling
        4. Optuna hyperparameter optimization
        5. Model training & evaluation
        6. Champion vs Challenger evaluation comparison
        7. Model promotion & registry update (if qualified)
        """
        try:
            logger.info(f"Triggering Automated Retraining Flow [Reason: {trigger_reason}]...")
            results = {"status": "success", "trigger_reason": trigger_reason}

            # Step 1: Ingestion
            train_df, test_df = self.ingestion.ingest_data()

            # Step 2: Quality Validation
            self.validator.run_validation(train_df, dataset_name="train_retrain")
            self.validator.run_validation(test_df, dataset_name="test_retrain")

            # Step 3: Feature Engineering
            tr_feat, te_feat = self.engineer.run_pipeline(train_df, test_df)

            # Step 4: Hyperparameter Optimization
            best_params, best_score = self.tuner.optimize(tr_feat, n_trials=3)
            results["best_hyperparams"] = best_params
            results["hpo_score"] = best_score

            # Step 5: Model Training
            candidate_model, candidate_metrics = self.trainer.train(
                tr_feat, te_feat, hyperparams=best_params
            )
            results["candidate_metrics"] = candidate_metrics

            # Load Baseline Model if available for Champion vs Challenger check
            manifest = self.registry._load_manifest()
            baseline_model = None
            if manifest.get("current_production_version"):
                try:
                    import joblib
                    baseline_model = joblib.load(self.config.paths.models_dir + "/model.joblib")
                except Exception:
                    baseline_model = None

            # Step 6: Champion vs Challenger Evaluation
            eval_result = self.evaluator.compare_models(
                candidate_model, baseline_model=baseline_model, test_df=te_feat
            )
            results["evaluation"] = eval_result

            # Step 7: Model Registration & Promotion
            if eval_result["should_promote"]:
                reg_meta = self.registry.register_model_version(
                    model_artifact_path=str(
                        self.trainer.models_dir / "model.joblib"
                    ),
                    metrics=candidate_metrics,
                    params=best_params,
                )
                self.registry.promote_to_production(reg_meta["version"])
                results["promoted_version"] = reg_meta["version"]
                logger.info(f"Automated retraining successfully promoted new model version [{reg_meta['version']}]!")
            else:
                results["promoted_version"] = None
                logger.info("Retrained candidate model did not meet promotion threshold. Champion retained.")

            return results

        except Exception as e:
            logger.error(f"Automated Retraining Flow failed: {str(e)}")
            raise MLOpsException(f"Error during Automated Retraining Execution: {str(e)}")
