# ADR 008: Advanced Infrastructure, CLI Orchestration, Explainability, and IaC

**Status**: Accepted  
**Date**: 2026-07-19  
**Authors**: MLOps Engineering Team  

---

## Context & Problem Statement

To transition an MLOps project into a Fortune-500 grade production platform, the repository must provide:
1. **Unified Developer CLI**: Standardized command interface for running pipeline steps without manually invoking python scripts.
2. **Model Explainability & Auditability**: Explaining individual predictions to regulators and auditors using Shapley feature attributions.
3. **Workflow Orchestration**: Industrial scheduling via Apache Airflow DAGs.
4. **Infrastructure as Code (IaC)**: Reproducible cloud environment provisioning via Terraform.
5. **Real-time Metrics Telemetry**: Prometheus exporter emitting histograms and gauges to Grafana.

---

## Architectural Decisions & Technology Evaluation

### 1. Unified CLI Orchestrator (`main.py` & `src/cli.py`)

* **Chosen Solution**: **Python Subcommand CLI Parser (`argparse` / Click style)**
* **What Problem It Solves**: Enforces single entrypoint interface (`python main.py [command]`) across all 7 platform phases.
* **Supported Commands**: `ingest`, `validate`, `feature-store`, `train`, `evaluate`, `explain`, `serve`, `monitor`, `retrain`.

---

### 2. Model Explainability Framework (SHAP)

* **Chosen Solution**: **SHAP (SHapley Additive exPlanations)**
* **What Problem It Solves**: Computes exact Game-Theoretic Shapley feature attribution values to explain why the model flagged a specific transaction as fraud.
* **Why SHAP over LIME**:
  - Mathematically consistent local feature attributions rooted in Shapley values.
  - Generates global feature importance summaries (`artifacts/reports/explainability_report.json`).

---

### 3. Workflow Orchestration (Apache Airflow)

* **Chosen Solution**: **Apache Airflow DAG (`orchestration/dags/mlops_pipeline_dag.py`)**
* **What Problem It Solves**: Manages task dependencies (`ingest` >> `validate` >> `feature_engineering` >> `retrain_and_promote`), retries, and failure alerts.
* **Alternatives Evaluated**:
  - **Dagster / Prefect**: Excellent modern orchestrators, but Apache Airflow remains the de facto enterprise standard across major tech companies.

---

### 4. Infrastructure as Code (Terraform)

* **Chosen Solution**: **Terraform HCL Declarative Modules (`infrastructure/terraform/`)**
* **What Problem It Solves**: Eliminates manual AWS console click-ops. Provisions EKS Kubernetes cluster, S3 artifact bucket, ECR container registry, and RDS PostgreSQL database in a single declarative plan.

---

## Final Enterprise Directory Layout

```text
MLproject/
├── .github/workflows/ci-cd.yaml
├── configs/
├── docs/adrs/001-008
├── feature_store/
├── infrastructure/
│   ├── k8s/ (deployment, service, hpa)
│   ├── monitoring/ (grafana_dashboard.json)
│   └── terraform/ (main.tf, variables.tf, outputs.tf)
├── orchestration/dags/
├── src/
│   ├── data/
│   ├── evaluation/ (evaluator, registry, explainability)
│   ├── feature_store/
│   ├── monitoring/ (drift, prometheus_exporter)
│   ├── retraining/
│   ├── serving/ (app, schemas)
│   ├── training/ (train, hpo, tracking)
│   ├── utils/ (config, logger, exception)
│   └── cli.py
├── static/ (index.html, style.css, app.js)
├── tests/unit/
├── Dockerfile
├── docker-compose.yaml
├── Makefile
├── main.py
├── pyproject.toml
└── README.md
```
