"""
evaluate.py
-----------
Generates exploratory data analysis (EDA) charts and a confusion matrix
for the trained model, saving all plots to the outputs/ folder.
"""

import pickle
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from src.preprocess import load_data, clean_data

sns.set_style("whitegrid")


def run_eda(save_dir="outputs"):
    os.makedirs(save_dir, exist_ok=True)
    df = clean_data(load_data())

    # 1. Churn distribution
    plt.figure(figsize=(5, 4))
    sns.countplot(data=df, x="Churn", palette="Set2")
    plt.title("Customer Churn Distribution")
    plt.savefig(f"{save_dir}/churn_distribution.png", bbox_inches="tight", dpi=120)
    plt.close()

    # 2. Churn by contract type
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Contract", hue="Churn", palette="Set2")
    plt.title("Churn by Contract Type")
    plt.xticks(rotation=15)
    plt.savefig(f"{save_dir}/churn_by_contract.png", bbox_inches="tight", dpi=120)
    plt.close()

    # 3. Monthly charges distribution by churn
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges", palette="Set2")
    plt.title("Monthly Charges vs Churn")
    plt.savefig(f"{save_dir}/monthly_charges_vs_churn.png", bbox_inches="tight", dpi=120)
    plt.close()

    # 4. Tenure distribution by churn
    plt.figure(figsize=(6, 4))
    sns.histplot(data=df, x="tenure", hue="Churn", multiple="stack", bins=20, palette="Set2")
    plt.title("Tenure Distribution by Churn")
    plt.savefig(f"{save_dir}/tenure_vs_churn.png", bbox_inches="tight", dpi=120)
    plt.close()

    print(f"Saved EDA charts to {save_dir}/")


def run_confusion_matrix(model_path="outputs/best_model.pkl", save_dir="outputs"):
    from src.preprocess import run_pipeline

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    model = bundle["model"]
    data = run_pipeline()
    preds = model.predict(data["X_test"])

    cm = confusion_matrix(data["y_test"], preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix - Best Model")
    plt.savefig(f"{save_dir}/confusion_matrix.png", bbox_inches="tight", dpi=120)
    plt.close()
    print(f"Saved confusion matrix -> {save_dir}/confusion_matrix.png")


if __name__ == "__main__":
    run_eda()
    run_confusion_matrix()
