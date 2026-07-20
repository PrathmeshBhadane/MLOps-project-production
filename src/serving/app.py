from pathlib import Path
from typing import Dict, Any, Tuple
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from src.utils.config import load_config, Config
from src.utils.logger import logger
from src.feature_store.feature_engineering import FeatureEngineer
from src.evaluation.registry import ModelRegistryManager
from src.serving.schemas import (
    TransactionRequest,
    PredictionResponse,
    BatchTransactionRequest,
    BatchPredictionResponse,
)

# Initialize FastAPI application
app = FastAPI(
    title="Production Fraud Detection Prediction API",
    description="Low-latency REST API serving real-time model inference and batch prediction workloads.",
    version="0.1.0",
)

# Load platform configuration & feature engineering pipeline
config: Config = load_config()
feature_engineer = FeatureEngineer(config)
registry_manager = ModelRegistryManager(config)

# Loaded model reference cache
_model_cache: Dict[str, Any] = {"model": None, "version": "v1"}


def get_production_model() -> Tuple[Any, str]:
    """
    Loads production model from disk or registry cache.
    """
    if _model_cache["model"] is not None:
        return _model_cache["model"], _model_cache["version"]

    models_dir = Path(config.paths.models_dir)
    model_path = models_dir / "model.joblib"

    if not model_path.exists():
        logger.warning(f"Production model binary not found at {model_path}. Building default fallback...")
        # Train default baseline model if missing
        from src.data.ingestion import DataIngestion
        from src.training.train import ModelTrainer
        ingest = DataIngestion(config)
        train_df, test_df = ingest.ingest_data()
        tr_feat, te_feat = feature_engineer.run_pipeline(train_df, test_df)
        trainer = ModelTrainer(config)
        model, _ = trainer.train(tr_feat, te_feat)
        _model_cache["model"] = model
        _model_cache["version"] = "v1-fallback"
        return model, "v1-fallback"

    model = joblib.load(model_path)
    
    # Extract version from manifest if available
    manifest = registry_manager._load_manifest()
    version = manifest.get("current_production_version") or "v1"

    _model_cache["model"] = model
    _model_cache["version"] = version
    logger.info(f"Loaded active production model version [{version}] into inference engine cache.")
    return model, version


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check() -> Dict[str, Any]:
    """
    Service health & readiness check endpoint.
    """
    _, version = get_production_model()
    return {
        "status": "healthy",
        "service": config.project.name,
        "environment": config.project.environment,
        "active_model_version": version,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
)
def predict(request: TransactionRequest) -> PredictionResponse:
    """
    Real-time single transaction fraud prediction endpoint.
    """
    try:
        model, version = get_production_model()
        
        # Convert request to pandas DataFrame
        raw_dict = request.model_dump()
        raw_df = pd.DataFrame([raw_dict])

        # Apply Feature Engineering pipeline
        transformed_df = feature_engineer.transform_features(raw_df, is_train=False)

        # Drop target if present
        feature_cols = [c for c in transformed_df.columns if c != config.training.target_column]
        X = transformed_df[feature_cols]

        if hasattr(model, "feature_names_in_"):
            # Ensure exact column presence and ordering matching model training fit
            for col in model.feature_names_in_:
                if col not in X.columns:
                    X[col] = 0.0
            X = X[model.feature_names_in_]

        prob = float(model.predict_proba(X)[0, 1]) if hasattr(model, "predict_proba") else float(model.predict(X)[0])
        is_fraud = bool(prob >= 0.5)

        return PredictionResponse(
            is_fraud=is_fraud,
            fraud_probability=prob,
            model_version=version,
            status="success",
        )
    except Exception as e:
        logger.error(f"Prediction failure: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference execution failed: {str(e)}",
        )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    status_code=status.HTTP_200_OK,
)
def predict_batch(request: BatchTransactionRequest) -> BatchPredictionResponse:
    """
    High-throughput batch transaction fraud prediction endpoint.
    """
    try:
        model, version = get_production_model()
        raw_dicts = [tx.model_dump() for tx in request.transactions]
        raw_df = pd.DataFrame(raw_dicts)

        transformed_df = feature_engineer.transform_features(raw_df, is_train=False)
        feature_cols = [c for c in transformed_df.columns if c != config.training.target_column]
        X = transformed_df[feature_cols]

        if hasattr(model, "feature_names_in_"):
            for col in model.feature_names_in_:
                if col not in X.columns:
                    X[col] = 0.0
            X = X[model.feature_names_in_]

        probs = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.predict(X)
        
        results = []
        for p in probs:
            prob_val = float(p)
            results.append(
                PredictionResponse(
                    is_fraud=bool(prob_val >= 0.5),
                    fraud_probability=prob_val,
                    model_version=version,
                    status="success",
                )
            )

        return BatchPredictionResponse(
            predictions=results,
            total_processed=len(results),
        )
    except Exception as e:
        logger.error(f"Batch prediction failure: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch inference failed: {str(e)}",
        )


@app.get("/api/drift")
def get_drift_status() -> Dict[str, Any]:
    """
    Executes statistical drift detection on reference train data vs test data.
    """
    try:
        from src.data.ingestion import DataIngestion
        from src.monitoring.drift import DriftDetector
        ingest = DataIngestion(config)
        tr, te = ingest.ingest_data()
        detector = DriftDetector(config)
        is_drifted, report = detector.run_monitoring(tr, te)
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/retrain")
def trigger_retraining() -> Dict[str, Any]:
    """
    Triggers end-to-end automated retraining pipeline.
    """
    try:
        from src.retraining.pipeline import AutomatedRetrainingPipeline
        retrainer = AutomatedRetrainingPipeline(config)
        res = retrainer.run_retraining_flow(trigger_reason="web_ui_dashboard")
        # Invalidate model cache
        _model_cache["model"] = None
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Mount static Dashboard directory
static_dir = Path("static")
if static_dir.exists():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory="static", html=True), name="static")

