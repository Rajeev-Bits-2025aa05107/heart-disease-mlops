import os
import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]


def download_and_clean_data(
    raw_path: str = "data/raw/heart_disease_raw.csv",
    processed_path: str = "data/processed/heart_disease_clean.csv",
) -> pd.DataFrame:
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)

    df = pd.read_csv(UCI_URL, names=COLUMNS, na_values="?")
    df.to_csv(raw_path, index=False)

    df = df.drop_duplicates().copy()

    for col in ["ca", "thal"]:
        df[col] = df[col].fillna(df[col].median())

    df["target"] = (df["target"] > 0).astype(int)

    int_cols = [
        "age", "sex", "cp", "trestbps", "chol", "fbs",
        "restecg", "thalach", "exang", "slope", "ca", "thal", "target"
    ]
    for col in int_cols:
        df[col] = df[col].astype(int)
    df["oldpeak"] = df["oldpeak"].astype(float)

    df.to_csv(processed_path, index=False)
    print(f"Saved cleaned dataset to {processed_path} with shape {df.shape}")
    return df


if __name__ == "__main__":
    download_and_clean_data()
