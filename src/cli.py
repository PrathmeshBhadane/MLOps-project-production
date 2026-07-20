import sys
import argparse
from typing import List, Optional
from src.utils.config import load_config, Config
from src.utils.logger import logger
from src.data.ingestion import DataIngestion
from src.data.validation import DataValidator
from src.feature_store.feature_engineering import FeatureEngineer
from src.training.train import ModelTrainer
from src.training.hpo import HyperparameterTuner
from src.evaluation.evaluator import ModelEvaluator
from src.monitoring.drift import DriftDetector
from src.retraining.pipeline import AutomatedRetrainingPipeline


def run_cli(args: Optional[List[str]] = None) -> None:
    """
    Unified Command Line Interface for the End-to-End MLOps Platform.
    Allows running individual or full pipeline execution steps directly from terminal.
    """
    parser = argparse.ArgumentParser(
        description="Production MLOps Platform CLI Orchestrator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available MLOps commands")

    # Command 1: Ingest
    subparsers.add_parser("ingest", help="Ingest raw data & create train/test split")

    # Command 2: Validate
    subparsers.add_parser("validate", help="Run data quality & schema validation audit")

    # Command 3: Feature Store
    subparsers.add_parser("feature-store", help="Execute feature engineering & update Feast feature store")

    # Command 4: Train
    train_parser = subparsers.add_parser("train", help="Train classification model")
    train_parser.add_argument("--hpo", action="store_true", help="Run Optuna hyperparameter optimization before training")

    # Command 5: Evaluate
    subparsers.add_parser("evaluate", help="Execute Champion vs Challenger model evaluation")

    # Command 6: Serve
    serve_parser = subparsers.add_parser("serve", help="Launch FastAPI prediction microservice")
    serve_parser.add_argument("--host", default="0.0.0.0", help="Binding host address")
    serve_parser.add_argument("--port", type=int, default=8000, help="Binding port number")

    # Command 7: Monitor
    subparsers.add_parser("monitor", help="Run Kolmogorov-Smirnov statistical feature drift analysis")

    # Command 8: Retrain
    subparsers.add_parser("retrain", help="Trigger automated end-to-end retraining flow")

    parsed = parser.parse_args(args or sys.argv[1:])
    config: Config = load_config()

    if not parsed.command:
        parser.print_help()
        return

    logger.info(f"Executing CLI command [{parsed.command}]...")

    if parsed.command == "ingest":
        ingest = DataIngestion(config)
        ingest.ingest_data()

    elif parsed.command == "validate":
        ingest = DataIngestion(config)
        tr, te = ingest.ingest_data()
        validator = DataValidator(config)
        validator.run_validation(tr, "train_cli")
        validator.run_validation(te, "test_cli")

    elif parsed.command == "feature-store":
        ingest = DataIngestion(config)
        tr, te = ingest.ingest_data()
        engineer = FeatureEngineer(config)
        engineer.run_pipeline(tr, te)

    elif parsed.command == "train":
        ingest = DataIngestion(config)
        tr, te = ingest.ingest_data()
        engineer = FeatureEngineer(config)
        tr_f, te_f = engineer.run_pipeline(tr, te)

        best_params = None
        if parsed.hpo:
            tuner = HyperparameterTuner(config)
            best_params, _ = tuner.optimize(tr_f, n_trials=5)

        trainer = ModelTrainer(config)
        trainer.train(tr_f, te_f, hyperparams=best_params)

    elif parsed.command == "evaluate":
        ingest = DataIngestion(config)
        tr, te = ingest.ingest_data()
        engineer = FeatureEngineer(config)
        _, te_f = engineer.run_pipeline(tr, te)
        trainer = ModelTrainer(config)
        model, _ = trainer.train(tr, te)
        evaluator = ModelEvaluator(config)
        res = evaluator.compare_models(model, baseline_model=None, test_df=te_f)
        print("Evaluation Result:", res)

    elif parsed.command == "serve":
        import uvicorn
        from src.serving.app import app
        uvicorn.run(app, host=parsed.host, port=parsed.port)

    elif parsed.command == "monitor":
        ingest = DataIngestion(config)
        tr, te = ingest.ingest_data()
        detector = DriftDetector(config)
        is_drift, report = detector.run_monitoring(tr, te)
        print(f"Drift Detected: {is_drift}, Share: {report['drift_share']:.2%}")

    elif parsed.command == "retrain":
        pipeline = AutomatedRetrainingPipeline(config)
        res = pipeline.run_retraining_flow(trigger_reason="cli_execution")
        print("Retraining Output:", res)


if __name__ == "__main__":
    run_cli()
