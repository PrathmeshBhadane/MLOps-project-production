# ADR 003: Feature Engineering, Train/Serve Skew, and Feature Store Architecture

**Status**: Accepted  
**Date**: 2026-07-19  
**Authors**: MLOps Engineering Team  

---

## Context & Problem Statement

In production Machine Learning platforms, two major architectural challenges emerge around features:
1. **Train/Serve Skew**: When feature transformation code used in offline training (e.g. pandas/Spark batch jobs) differs slightly from online inference code (e.g. FastAPI Python/C++ logic), resulting in severe model accuracy drops in production.
2. **Point-in-Time Data Leakage**: In historical data joins, including future events relative to the prediction timestamp leads to unrealistically high offline test metrics that fail in real-world deployment.

To solve these problems, we need a unified **Feature Layer** with an enterprise **Feature Store**.

---

## Architectural Decisions & Technology Evaluation

### 1. Feature Engineering Design

* **Chosen Solution**: **Stateless & State-Encapsulated Feature Pipeline (`FeatureEngineer`)**
* **What Problem It Solves**: Enforces log scaling, cyclical time encoding (`hour_sin`, `hour_cos`), and standardized PCA scaling without leaking test set statistics into training fits.
* **Why We Chose It**:
  - `scaler.fit_transform` is strictly executed on training splits only.
  - Cyclical trigonometric transformation captures 24-hour periodic behavior without artificial boundary jumps at midnight (23:59 -> 00:00).

---

### 2. Feature Store Architecture (Feast)

* **Chosen Solution**: **Feast (Feature Store for Machine Learning)**
* **What Problem It Solves**: Single source of truth for features. Guarantees point-in-time correctness for batch model training while serving low-latency features to production prediction APIs.
* **Why We Chose Feast**:
  - **Open Source & Production Ready**: No vendor lock-in; integrates natively with Python, Kubernetes, Redis, and Parquet/Postgres.
  - **Decoupled Architecture**: Pluggable offline store (File/DuckDB/BigQuery/Snowflake) and online store (Redis/SQLite/DynamoDB).
* **Alternatives Evaluated**:
  - **Tecton**: Enterprise managed feature store; powerful, but proprietary and expensive.
  - **Hopsworks**: Great open-source platform, but requires running its entire ecosystem infrastructure.
  - **AWS SageMaker Feature Store**: Cloud-locked to AWS.
* **Industry Trade-offs**: Tech giants like Uber (Palette), DoorDash, and Airbnb (Zipline) use dedicated feature stores to allow data science teams to publish features once and reuse them across hundreds of real-time prediction services.

---

## Consequences & Next Steps

* **Positive**:
  - Zero train/serve skew between training dataset generation and REST prediction endpoints.
  - Features saved cleanly to `data/processed/features_train.csv` and `data/processed/features_test.csv`.
* **Next Steps**:
  - Phase 4: Implement **Model Training Pipeline**, **Hyperparameter Optimization with Optuna**, and **Experiment Tracking with MLflow**.
