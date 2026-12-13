End-to-End Heart Disease Risk Prediction — Production MLOps Pipeline

Course: Machine Learning Operations (AIMLCZG523) — Assignment 01  
Institution: Birla Institute of Technology & Science (BITS), Pilani (WILP)  
Author: Rajeev Singla (2025aa05107)  
GitHub Repository: https://github.com/Rajeev-Bits-2025aa05107/heart-disease-mlops

1. Project Overview

This repository implements an end-to-end, reproducible, cloud-ready Machine Learning Operations (MLOps) solution that predicts cardiovascular heart disease risk from clinical patient attributes sourced from the UCI Heart Disease Dataset (Cleveland cohort). Beyond offline model training, the system enforces automated data validation, experiment tracking with MLflow, unified preprocessing-plus-inference serialization (scikit-learn ColumnTransformer + Pipeline), automated linting and unit testing via GitHub Actions CI/CD, containerized REST serving with FastAPI and Docker, multi-replica orchestration on Kubernetes, and real-time telemetry using Prometheus and Grafana.

2. System Architecture

mermaid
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
3. Repository Structure
Plaintext
heart-disease-mlops/
├── .github/
│   └── workflows/
│       └── mlops-pipeline.yml        # Automated Ruff lint, Pytest, artifact upload & Docker build
├── data/
│   ├── raw/
│   │   └── heart_disease_raw.csv     # Raw UCI Cleveland dataset (303 records)
│   └── processed/
│       └── heart_disease_clean.csv   # Imputed, binary-encoded dataset ready for training
├── k8s/
│   ├── deployment.yaml               # Kubernetes Deployment (2 replicas, resource limits, health probes)
│   └── service.yaml                  # Kubernetes LoadBalancer Service exposing port 8080 -> 8000
├── models/
│   └── heart_disease_pipeline.joblib # Serialized ColumnTransformer + tuned LogisticRegression pipeline
├── monitoring/
│   └── prometheus.yml                # Prometheus scrape configuration targeting FastAPI /metrics
├── notebooks/                        # Exploratory prototyping workspace
├── reports/
│   └── figures/                      # High-DPI EDA, Confusion Matrix & ROC visualizations
├── screenshots/                      # Verification screenshots (MLflow, Docker, Swagger, CI/CD, K8s, Grafana)
├── src/
│   ├── __init__.py
│   ├── data_prep.py                  # Automated dataset download, missing-value handling & binary encoding
│   ├── eda.py                        # Statistical visualization generator
│   ├── train.py                      # Cross-validated GridSearchCV training & MLflow logging
│   └── app.py                        # FastAPI serving app with Pydantic validation, logging & Prometheus
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py              # Unit & API integration tests executed by Pytest
├── Dockerfile                        # Multi-layer slim Python 3.11 container image definition
├── requirements.txt                  # Pinned deterministic Python dependencies
└── README.md                         # Project documentation & reproduction instructions
4. Model Benchmark Summary
Two candidate classifiers were evaluated using a leak-free ColumnTransformer preprocessing pipeline (SimpleImputer + StandardScaler for continuous features; SimpleImputer + OneHotEncoder for categorical features) with 5-Fold Stratified Cross-Validation (GridSearchCV, optimized for roc_auc):

Model	Tuned Hyperparameters	CV ROC-AUC	Test Accuracy	Test Precision	Test Recall	Test F1-Score	Test ROC-AUC
Logistic Regression (Selected)	C=1.0, solver='liblinear'	0.9025	88.52%	83.87%	92.86%	0.8814	0.9665
Random Forest Classifier	max_depth=4, min_samples_split=2, n_estimators=100	0.9014	83.61%	82.14%	82.14%	0.8214	0.9437
Selection Rationale: Regularized Logistic Regression outperformed Random Forest across every holdout evaluation metric, achieving 92.86% recall (minimizing false negatives in clinical screening) and 0.9665 test ROC-AUC.


5. Setup & Local Reproduction Instructions
5.1 Environment Setup
Bash
git clone https://github.com/Rajeev-Bits-2025aa05107/heart-disease-mlops.git
cd heart-disease-mlops

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
5.2 Data Preparation, EDA & Model Training
Bash
python src/data_prep.py
python src/eda.py
python src/train.py

# Launch MLflow Tracking UI on [http://127.0.0.1:5000](http://127.0.0.1:5000)
mlflow ui --port 5000
5.3 Code Quality & Automated Testing
Bash
ruff check src tests
pytest -v
5.4 Docker Container Build & Local Inference Test
Bash
docker build -t heart-disease-api:v1 .
docker run -d -p 8000:8000 --name heart-api-test heart-disease-api:v1

curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"age":58,"sex":1,"cp":4,"trestbps":140,"chol":241,"fbs":0,"restecg":0,"thalach":123,"exang":1,"oldpeak":0.2,"slope":2,"ca":0,"thal":7}'
Sample Response:


JSON
{
  "prediction": 1,
  "confidence": 0.8997,
  "risk_category": "High Risk"
}
5.5 Kubernetes Deployment & Prometheus/Grafana Monitoring
Bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl get pods,svc

# Start Prometheus (port 9090) & Grafana (port 3000)
docker run -d --name prometheus -p 9090:9090 -v "${PWD}/monitoring/prometheus.yml:/etc/prometheus/prometheus.yml" prom/prometheus
docker run -d --name grafana -p 3000:3000 grafana/grafana
•	Swagger UI: http://localhost:8080/docs
•	Prometheus Metrics: http://localhost:8080/metrics
•	Prometheus UI: http://localhost:9090/targets
•	Grafana Dashboard: http://localhost:3000 (admin / admin)
