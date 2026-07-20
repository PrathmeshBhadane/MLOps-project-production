# ADR 005: Model Registry, Lifecycle Governance, and Promotion Architecture

**Status**: Accepted  
**Date**: 2026-07-19  
**Authors**: MLOps Engineering Team  

---

## Context & Problem Statement

Deploying unvalidated ML models directly to production prediction APIs risks catastrophic business outage (e.g. approving fraudulent transactions or dropping user conversion). Without a formal **Model Registry & Governance Framework**:
1. **Uncontrolled Production Deployment**: No formal sign-off or automated threshold check before deploying binaries.
2. **Lack of Model Lineage**: Inability to map an active production API back to its exact training data version, hyperparameter configuration, or git commit.
3. **No Rollback Capabilities**: If a deployed model degrades under live traffic, rolling back requires manually re-running training pipelines.

---

## Architectural Decisions & Technology Evaluation

### 1. Champion vs Challenger Evaluation Pattern (`ModelEvaluator`)

* **Chosen Solution**: **Automated Benchmark Gatekeeper with Gain Delta Thresholds**
* **What Problem It Solves**: Enforces that candidate models must demonstrate statistically significant improvement (`min_roc_auc_gain >= 0.005`) on held-out benchmark datasets before being allowed to replace incumbent production champion models.
* **Why We Chose It**: Prevents marginal models or overfitted models from overwriting stable production baselines.

---

### 2. Model Registry & Lifecycle Governance (`ModelRegistryManager`)

* **Chosen Solution**: **JSON Manifest Registry + MLflow Model Registry Stage Transitions**
* **What Problem It Solves**: Explicitly manages lifecycle state transitions: `Staging` (candidate trial) -> `Production` (live serving champion) -> `Archived` (retired champion).
* **Why We Chose It**:
  - Deterministic version manifest (`artifacts/models/registry_manifest.json`) provides zero-latency version metadata inspection.
  - Maintains versioned binary backups (`artifacts/models/v1/model.joblib`) enabling instant zero-downtime rollbacks.
* **Alternatives Evaluated**:
  - **Manual S3/Blob Path Replacement**: High risk of overwriting production model binaries accidentally.
  - **Cloud-only Registries (SageMaker / Vertex AI)**: Vendor lock-in, hard to run locally in CI/CD pipelines.

---

### 3. Production Deployment Strategy Evaluation

| Strategy | Description | Best For | Trade-offs |
|---|---|---|---|
| **Shadow Deployment** | Challenger receives live traffic copy in parallel; predictions logged but not returned to users. | High-risk financial/fraud models | Requires 2x serving infrastructure |
| **Canary Deployment** | 5% of live traffic routed to Challenger; gradually scaled up if error rate remains low. | User-facing recommendation systems | Requires smart API load balancer |
| **Blue/Green Swap** | Instant atomic swap of production pointer from v1 (Blue) to v2 (Green). | Lightweight REST APIs (Our Choice) | Fast, simple rollback capability |

---

## Consequences & Next Steps

* **Positive**:
  - Enterprise governance: Only validated challenger models can be promoted to `Production`.
  - Instant rollback capability supported via versioned manifests.
* **Next Steps**:
  - Phase 6: Build **FastAPI Model Serving Service**, **Docker Containerization**, and **REST Prediction APIs**.
