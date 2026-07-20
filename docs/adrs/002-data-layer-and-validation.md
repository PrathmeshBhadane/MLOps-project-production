# ADR 002: Data Ingestion, Data Quality Validation, and Data Versioning

**Status**: Accepted  
**Date**: 2026-07-19  
**Authors**: MLOps Engineering Team  

---

## Context & Problem Statement

Machine learning systems are uniquely vulnerable to **data corruption, schema shifts, and silent pipeline failures**. Unlike traditional software where bad input usually triggers an exception, invalid ML data (e.g. missing values, column drift, unexpected nulls, label flip) silently degrades model performance in production without throwing errors.

To build a enterprise-grade data layer, we need:
1. **Automated Ingestion Pipeline**: Deterministic dataset split and artifact storage.
2. **Schema & Quality Contract Enforcement**: Automated missingness and boundary checks.
3. **Data Versioning Strategy**: Tracking datasets alongside model code for 100% auditability and reproducibility.

---

## Architectural Decisions & Technology Evaluation

### 1. Data Ingestion Architecture

* **Chosen Solution**: **Stratified Preprocessing Ingestion Pipeline (`DataIngestion`)**
* **What Problem It Solves**: Guarantees deterministic train/test splits that preserve extreme class imbalance ratios (e.g., Credit Card Fraud with ~0.17% to 2% positive cases).
* **Why We Chose It**:
  - Enforces explicit directory separation (`data/raw/` vs `data/processed/`).
  - Ensures random seed reproducibility across training runs.

---

### 2. Data Quality & Schema Validation

* **Chosen Solution**: **Schema-Driven Data Quality Engine (`DataValidator`) Exporting Machine-Readable Reports**
* **What Problem It Solves**: Catches missing columns, high null ratios, and invalid data types before data reaches the feature engineering and model training pipelines.
* **Why We Chose It**:
  - Exports JSON validation reports (`artifacts/reports/data_validation_raw.json`) ingested by monitoring and CI pipelines.
  - Blocks invalid data from contaminating downstream feature stores or retraining jobs.
* **Alternatives Evaluated**:
  - **Great Expectations / Deepchecks**: Industry standard for complex suite expectations, but adds heavy dependency overhead during early lightweight ingestion stages.
  - **Pandera**: Excellent for Pydantic-style DataFrame validation; our custom `DataValidator` mirrors Pandera contracts without adding external overhead.
* **Enterprise Trade-offs**: Large tech companies enforce data contracts at the ingestion bus (Kafka/EventBridge/Snowflake) using Apache Avro schemas or Protobuf definitions.

---

### 3. Data Versioning (DVC vs Alternatives)

* **Chosen Solution**: **Data Version Control (DVC) + Git Metadata Hash Tracking**
* **What Problem It Solves**: Git cannot store large tabular or binary dataset files. DVC tracks dataset hashes (`.dvc` files) in Git while storing raw datasets in remote object storage (S3/GCS/Azure Blob).
* **Alternatives Evaluated**:
  - **Git-LFS**: Limited scalability, expensive storage, poor pipeline integration.
  - **LakeFS**: Git-like operations for object storage; excellent for data lakes, but complex setup for lightweight repos.

---

## Consequences & Next Steps

* **Positive**:
  - Full data lineage and contract validation on raw data.
  - Machine-readable validation reports stored in `artifacts/reports/`.
* **Next Steps**:
  - Phase 3: Build the **Feature Layer** with Feature Engineering, Feature Pipelines, and **Feast Feature Store**.
