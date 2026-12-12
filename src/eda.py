import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def run_eda(
    data_path: str = "data/processed/heart_disease_clean.csv",
    out_dir: str = "reports/figures"
):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x="target", palette="Set2", hue="target", legend=False)
    ax.set_title("Heart Disease Target Distribution (0 = No Disease, 1 = Disease)")
    ax.set_xlabel("Diagnosis Class")
    ax.set_ylabel("Patient Count")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/01_class_balance.png", dpi=200)
    plt.close()

    num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    df[num_cols].hist(bins=15, figsize=(12, 8), color="#2b5c8f", edgecolor="black")
    plt.suptitle("Distribution of Continuous Clinical Features", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/02_feature_histograms.png", dpi=200)
    plt.close()

    plt.figure(figsize=(11, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/03_correlation_heatmap.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    sns.countplot(data=df, x="cp", hue="target", palette="viridis")
    plt.title("Chest Pain Type (cp) vs. Heart Disease Presence")
    plt.xlabel("Chest Pain Type (1-4)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/04_cp_vs_target.png", dpi=200)
    plt.close()

    print(f"Saved 4 EDA plots to {out_dir}/")


if __name__ == "__main__":
    run_eda()
