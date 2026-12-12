import os
from fastapi.testclient import TestClient
from src.data_prep import download_and_clean_data
from src.train import train_and_track
from src.app import app, load_model


def test_data_cleaning():
    df = download_and_clean_data(
        raw_path="data/raw/heart_disease_raw.csv",
        processed_path="data/processed/heart_disease_clean.csv"
    )
    assert not df.empty
    assert df.isna().sum().sum() == 0
    assert set(df["target"].unique()).issubset({0, 1})


def test_model_training_and_artifact():
    train_and_track(
        data_path="data/processed/heart_disease_clean.csv",
        model_out_path="models/heart_disease_pipeline.joblib"
    )
    assert os.path.exists("models/heart_disease_pipeline.joblib")


def test_api_predict_endpoint():
    load_model()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    sample_payload = {
        "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
        "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
        "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6
    }
    resp = client.post("/predict", json=sample_payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in [0, 1]
    assert 0.0 <= body["confidence"] <= 1.0
