# ADR 006: Model Serving Architecture, FastAPI, and Docker Containerization

**Status**: Accepted  
**Date**: 2026-07-19  
**Authors**: MLOps Engineering Team  

---

## Context & Problem Statement

Serving Machine Learning models in production requires microsecond latency, high concurrency, strict request validation, and reproducible container environments. Running model inference scripts bare-metal in ad-hoc Python sessions risks environment drift, missing system libraries, and single-threaded request blocking under load.

To deploy production prediction APIs, we need:
1. **High-Throughput ASGI Web Framework**
2. **Strict Request/Response Type Validation**
3. **Reproducible Container Isolation Architecture**

---

## Architectural Decisions & Technology Evaluation

### 1. Web Framework Selection (FastAPI)

* **Chosen Solution**: **FastAPI + Uvicorn ASGI Server**
* **What Problem It Solves**: Asynchronous event-loop execution allows handling concurrent prediction requests without thread blocking during feature transformations.
* **Why We Chose FastAPI**:
  - **Pydantic Data Contracts**: Automatic validation of JSON payloads; invalid types return `422 Unprocessable Entity` before hitting inference code.
  - **Interactive OpenAPI / Swagger Documentation**: Auto-generates `/docs` specifications.
  - **High Performance**: Benchmarks 3x-5x faster than WSGI frameworks (Flask/Django).

---

### 2. Serving Framework Trade-offs

| Framework | Architecture Type | Pros | Cons / Trade-offs |
|---|---|---|---|
| **FastAPI** | Generic ASGI Microservice | Total architectural control, lightweight, instant setup | Manual batching & model caching setup |
| **BentoML** | ML Serving Framework | Adaptive batching out-of-the-box, standardized build runners | Extra abstraction layer over model binaries |
| **KServe** | Kubernetes Native Serving | Autoscaling to zero, GPU slicing, traffic split canary routing | Complex Kubernetes operator installation required |
| **TorchServe / Triton** | Framework Specific (PyTorch/TensorRT) | Optimized C++ CUDA kernels for deep learning | Heavy footprint for tabular tree models |

---

### 3. Containerization Strategy (`Dockerfile` & `docker-compose.yaml`)

* **Chosen Solution**: **Multi-Stage Docker Container Build with Non-Root Security Privileges**
* **What Problem It Solves**: Guarantees identical execution runtime across local developer machines, CI/CD pipelines, and production Kubernetes pods.
* **Why Multi-Stage**:
  - `builder` stage compiles dependencies and wheel artifacts.
  - `runner` stage contains minimal runtime footprint (`python:3.10-slim`), eliminating build compilers (`gcc`) and reducing container attack surface.
  - Runs under unprivileged user (`USER mlops`) for container security compliance.

---

## Consequences & Next Steps

* **Positive**:
  - Production REST endpoints `/health`, `/predict`, and `/predict/batch` available at `http://localhost:8000`.
  - Fully containerized via `Dockerfile` and `docker-compose.yaml`.
* **Next Steps**:
  - Phase 7: Implement **Production Deployment on Kubernetes, Prometheus/Grafana Monitoring, Evidently AI Drift Detection, and Automated Retraining Pipeline**.
