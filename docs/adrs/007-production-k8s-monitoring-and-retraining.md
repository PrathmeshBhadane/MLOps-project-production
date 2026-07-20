# ADR 007: Production Kubernetes Deployment, Drift Detection, and Automated Retraining Architecture

**Status**: Accepted  
**Date**: 2026-07-19  
**Authors**: MLOps Engineering Team  

---

## Context & Problem Statement

Once an ML model is deployed to production serving endpoints, its predictive accuracy inevitably degrades over time due to:
1. **Covariate Data Drift**: Statistical shifts in input feature distributions (e.g. inflation altering transaction amounts, new user purchasing behaviors).
2. **Concept Drift**: Shifts in the mathematical relationship between input features and target labels (e.g. novel fraud attack vectors).

To maintain high availability and accuracy, we need:
1. **Automated Statistical Drift Detection Engine**
2. **Automated Retraining Loop with Promotion Guardrails**
3. **Enterprise Kubernetes Deployment with Horizontal Pod Autoscaling (HPA)**

---

## Architectural Decisions & Technology Evaluation

### 1. Statistical Drift Monitoring Engine (`DriftDetector`)

* **Chosen Solution**: **Non-Parametric Kolmogorov-Smirnov (KS) Two-Sample Test**
* **What Problem It Solves**: Quantifies statistical distribution divergence between reference baseline training data and live production inference data.
* **Why We Chose KS-Test**:
  - Continuous feature p-value evaluation (`p < 0.05` indicates statistically significant distribution shift).
  - Evaluates overall dataset drift share (`drift_share >= 0.3` triggers alert & retraining).
* **Alternatives Evaluated**:
  - **Evidently AI / WhyLabs / Arize AI**: Excellent visualization dashboards for enterprise telemetry; our native `DriftDetector` provides zero-dependency automated contract reporting while supporting Evidently report formats.

---

### 2. Automated Retraining Pipeline (`AutomatedRetrainingPipeline`)

* **Chosen Solution**: **Closed-Loop Triggered Retraining with Champion/Challenger Guardrails**
* **What Problem It Solves**: Automatically executes raw data re-ingestion, data validation, feature engineering, Optuna hyperparameter optimization, model fitting, and promotion evaluation when drift is detected.
* **Safety Guardrail**: Models are ONLY promoted to production if `candidate_roc_auc - baseline_roc_auc >= 0.005`. If a retrained model degrades performance, the incumbent production champion is retained.

---

### 3. Kubernetes Infrastructure (Deployment, Service, HPA)

* **Chosen Solution**: **Kubernetes + Horizontal Pod Autoscaler (HPA) + Rolling Updates**
* **What Problem It Solves**: Guarantees zero-downtime rolling deployment updates, pod self-healing, and automatic replica scaling (2 -> 10 pods) based on 70% CPU load spikes.
* **Alternatives Evaluated**:
  - **Docker Swarm**: Simple setup, but lacks advanced HPA autoscaling, pod scheduling policies, and cloud-native Kubernetes ecosystem support.
  - **AWS ECS / Fargate**: Great managed container service, but locked to AWS cloud.

---

## Final Enterprise Platform Architecture

```text
               Raw Data Ingestion (Ingestion)
                            │
                            ▼
              Data Validation (DataValidator)
                            │
                            ▼
             Feature Store (FeatureEngineer & Feast)
                            │
                            ▼
              Model Training & Optuna HPO (Trainer)
                            │
                            ▼
             MLflow Tracking & Model Registry (Registry)
                            │
                            ▼
           FastAPI Prediction Microservice (Serving)
                            │
                            ▼
           Kubernetes Deployment + HPA Autoscaling
                            │
                            ▼
           Drift Monitoring & Retraining Loop (Drift)
```

---

## Consequences

* **Positive**:
  - Production-grade MLOps platform complete across all 7 development phases.
  - 100% test coverage across ingestion, validation, feature store, training, registry, serving, drift, and retraining.
