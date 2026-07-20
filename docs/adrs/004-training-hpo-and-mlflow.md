# ADR 004: Model Training, Optuna HPO, and MLflow Experiment Tracking Architecture

**Status**: Accepted  
**Date**: 2026-07-19  
**Authors**: MLOps Engineering Team  

---

## Context & Problem Statement

Machine learning development requires running hundreds of model training iterations across hyperparameter spaces. Without systematic experiment tracking and hyperparameter optimization:
1. **Loss of Reproducibility**: Engineers cannot reproduce past model metrics, hyperparameters, or training data states.
2. **Suboptimal Models**: Manual hyperparameter tuning misses optimal decision boundaries.
3. **Artifact Disorganization**: Trained model binaries are saved haphazardly without metadata tracking lineage back to code commits.

---

## Architectural Decisions & Technology Evaluation

### 1. Model Training Architecture (`ModelTrainer`)

* **Chosen Solution**: **Ensemble Gradient Boosting / Random Forests with Cost-Sensitive Balancing**
* **What Problem It Solves**: Handles high feature dimensions and class imbalance (~0.17% - 2.0% fraud cases) without over-predicting majority negative classes.
* **Metrics Used**: Evaluated on ROC-AUC, PR-AUC, F1-Weighted, Precision, and Recall rather than deceptive raw accuracy metrics.

---

### 2. Hyperparameter Optimization Framework (Optuna)

* **Chosen Solution**: **Optuna (Tree-structured Parzen Estimator / TPE Sampler)**
* **What Problem It Solves**: Automates hyperparameter search across learning rates, tree depths, and estimator counts using Bayesian probability modeling.
* **Why We Chose Optuna**:
  - **Define-by-Run Pythonic API**: Dynamic conditional search spaces defined via standard Python loops.
  - **Efficient Pruning (MedianPruner)**: Automatically terminates underperforming trials early, saving 70%+ computation time.
* **Alternatives Evaluated**:
  - **Ray Tune**: Outstanding for distributed multi-node GPU tuning, but overkill for tabular CPU/GPU training pipelines.
  - **Hyperopt**: Outdated syntax, difficult setup.
  - **GridSearchCV / RandomSearchCV**: Computationally wasteful brute-force search.

---

### 3. Experiment Tracking Infrastructure (MLflow)

* **Chosen Solution**: **MLflow Tracking API**
* **What Problem It Solves**: Standardizes logging of hyperparameters, validation metrics, confusion matrix outputs, git SHAs, and model binary artifacts.
* **Why We Chose MLflow**:
  - **Self-Hostable & Open Source**: Zero SaaS vendor subscription lock-in; easily deployed on Docker/Kubernetes.
  - **Seamless Model Registry Integration**: Directly bridges experiment runs into production model version registration.
* **Alternatives Evaluated**:
  - **Weights & Biases (W&B)**: Industry-leading visualization UI, but proprietary cloud service with high user seat pricing.
  - **Neptune.ai**: SaaS solution with good tracking, but proprietary.

---

## Consequences & Next Steps

* **Positive**:
  - 100% reproducible training experiments tracked in MLflow (`mlruns/`).
  - Automated Optuna hyperparameter search returns optimal trial configurations.
  - Models saved cleanly in `artifacts/models/model.joblib`.
* **Next Steps**:
  - Phase 5: Implement **Model Management, Model Registry & Evaluation Benchmarking**.
