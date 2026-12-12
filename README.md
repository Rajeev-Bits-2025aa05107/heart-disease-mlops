# End-to-End Heart Disease Risk Prediction — Production MLOps Pipeline

**Course:** Machine Learning Operations (`AIMLCZG523`) — Assignment 01  
**Institution:** Birla Institute of Technology & Science (BITS), Pilani (WILP)  
**Author:** Rajeev Singla (`2025aa05107`)  
**GitHub Repository:** [https://github.com/Rajeev-Bits-2025aa05107/heart-disease-mlops](https://github.com/Rajeev-Bits-2025aa05107/heart-disease-mlops)

---

## 1. Project Overview

This repository implements an end-to-end, reproducible, cloud-ready Machine Learning Operations (MLOps) solution that predicts cardiovascular heart disease risk from clinical patient attributes sourced from the **UCI Heart Disease Dataset** (Cleveland cohort). Beyond offline model training, the system enforces automated data validation, experiment tracking with **MLflow**, unified preprocessing-plus-inference serialization (`scikit-learn` `ColumnTransformer` + `Pipeline`), automated linting and unit testing via **GitHub Actions CI/CD**, containerized REST serving with **FastAPI** and **Docker**, multi-replica orchestration on **Kubernetes**, and real-time telemetry using **Prometheus** and **Grafana**.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph DataLayer["1. Data Acquisition & EDA"]
        UCI[(UCI ML Repository<br/>processed.cleveland.data)] --> Prep[src/data_prep.py<br/>Schema Validation, Median Imputation, Binary Target]
        Prep --> Clean[(data/processed/heart_disease_clean.csv)]
        Clean --> EDA[src/eda.py<br/>Class Balance, Histograms, Correlation Heatmap]
    end

    subgraph TrainingLayer["2. Experiment Tracking & Packaging"]
        Clean --> Train[src/train.py<br/>ColumnTransformer + Stratified 5-Fold GridSearchCV]
        Train --> MLflow[(MLflow Tracking Server<br/>Params, Metrics, CM & ROC Plots, Model Registry)]
        Train --> Artifact[models/heart_disease_pipeline.joblib]
    end

    subgraph CICDLayer["3. Automated CI/CD Quality Gate (GitHub Actions)"]
        Repo[GitHub Push / PR to main] --> Ruff[Ruff Static Code Linter]
        Ruff --> Pytest[Pytest Unit & Integration Suite]
        Pytest --> Upload[Upload Model & Figure Artifacts]
        Upload --> DockerBuild[Docker Image Build Validation]
    end

    subgraph ProdLayer["4. Production Serving & Observability"]
        Artifact --> DockerImg[Docker Image: heart-disease-api:v1]
        DockerImg --> K8sDeploy[Kubernetes Deployment<br/>2 Replicas + Liveness Probes]
        K8sDeploy --> K8sSvc[Kubernetes LoadBalancer Service<br/>http://localhost:8080]
        K8sSvc --> FastAPI[FastAPI Inference Service<br/>POST /predict | GET /health | GET /metrics]
        FastAPI --> Prom[Prometheus Scraper<br/>5s Scrape Interval]
        Prom --> Grafana[Grafana Observability Dashboard<br/>Request Rate & P95 Latency]
    end