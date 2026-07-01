"""
train_model.py
---------------
Trains and compares two classification models (Logistic Regression and
Random Forest) for predicting customer churn, then saves the best model.
"""

import pickle
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.preprocess import run_pipeline


def train_and_compare():
    data = run_pipeline()
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42
        ),
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        results[name] = {
            "accuracy": accuracy_score(y_test, preds),
            "f1_score": f1_score(y_test, preds),
            "roc_auc": roc_auc_score(y_test, probs),
        }
        trained_models[name] = model

    # pick best model by ROC-AUC (good metric for imbalanced-ish churn data)
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = trained_models[best_name]

    print("Model comparison:")
    for name, metrics in results.items():
        print(f"  {name}: {metrics}")
    print(f"\nBest model: {best_name}")

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/best_model.pkl", "wb") as f:
        pickle.dump(
            {
                "model": best_model,
                "scaler": data["scaler"],
                "encoders": data["encoders"],
                "feature_cols": data["feature_cols"],
            },
            f,
        )

    print("Saved best model -> outputs/best_model.pkl")

    if hasattr(best_model, "feature_importances_"):
        importances = sorted(
            zip(data["feature_cols"], best_model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
        print("\nTop feature importances:")
        for feat, imp in importances[:5]:
            print(f"  {feat}: {imp:.3f}")

    return results, best_name


if __name__ == "__main__":
    train_and_compare()
