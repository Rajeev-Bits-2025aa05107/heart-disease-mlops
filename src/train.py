import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay
)

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer(transformers=[
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES)
    ])


def train_and_track(
    data_path: str = "data/processed/heart_disease_clean.csv",
    model_out_path: str = "models/heart_disease_pipeline.joblib"
):
    os.makedirs(os.path.dirname(model_out_path), exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)

    df = pd.read_csv(data_path)
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.set_experiment("Heart_Disease_Prediction_MLOps")

    models_config = {
        "LogisticRegression": {
            "estimator": LogisticRegression(max_iter=1000, random_state=42),
            "params": {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__solver": ["liblinear", "lbfgs"]
            }
        },
        "RandomForest": {
            "estimator": RandomForestClassifier(random_state=42),
            "params": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [4, 6, None],
                "classifier__min_samples_split": [2, 5]
            }
        }
    }

    best_overall_auc = -1.0
    best_overall_pipeline = None
    best_model_name = ""

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, cfg in models_config.items():
        with mlflow.start_run(run_name=f"{name}_GridSearch"):
            pipe = Pipeline(steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", cfg["estimator"])
            ])

            grid = GridSearchCV(
                pipe, param_grid=cfg["params"], cv=cv, scoring="roc_auc", n_jobs=-1
            )
            grid.fit(X_train, y_train)

            best_model = grid.best_estimator_
            y_pred = best_model.predict(X_test)
            y_prob = best_model.predict_proba(X_test)[:, 1]

            metrics = {
                "cv_best_roc_auc": float(grid.best_score_),
                "test_accuracy": float(accuracy_score(y_test, y_pred)),
                "test_precision": float(precision_score(y_test, y_pred)),
                "test_recall": float(recall_score(y_test, y_pred)),
                "test_f1": float(f1_score(y_test, y_pred)),
                "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
            }

            mlflow.log_params(grid.best_params_)
            mlflow.log_metrics(metrics)

            cm_path = f"reports/figures/cm_{name}.png"
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
            plt.title(f"Confusion Matrix - {name}")
            plt.savefig(cm_path, dpi=150, bbox_inches="tight")
            plt.close()
            mlflow.log_artifact(cm_path)

            roc_path = f"reports/figures/roc_{name}.png"
            RocCurveDisplay.from_predictions(y_test, y_prob)
            plt.title(f"ROC Curve - {name}")
            plt.savefig(roc_path, dpi=150, bbox_inches="tight")
            plt.close()
            mlflow.log_artifact(roc_path)

            mlflow.sklearn.log_model(best_model, artifact_path="model")

            print(f"[{name}] Best Params: {grid.best_params_}")
            print(f"[{name}] Metrics: {metrics}")

            if metrics["test_roc_auc"] > best_overall_auc:
                best_overall_auc = metrics["test_roc_auc"]
                best_overall_pipeline = best_model
                best_model_name = name

    joblib.dump(best_overall_pipeline, model_out_path)
    print(f"\nSaved winning model ({best_model_name}, ROC-AUC={best_overall_auc:.4f}) to {model_out_path}")


if __name__ == "__main__":
    train_and_track()
