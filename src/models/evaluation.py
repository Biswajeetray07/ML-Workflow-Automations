import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, f1_score


def find_best_threshold(y_true, y_prob):
    best_f1 = 0
    best_threshold = 0.5

    for t in np.arange(0.1, 0.9, 0.05):
        preds = (y_prob >= t).astype(int)
        score = f1_score(y_true, preds)

        if score > best_f1:
            best_f1 = score
            best_threshold = t

    return best_threshold, best_f1


def evaluate_model(model_path, X_test, y_test):
    model = joblib.load(model_path)

    # Probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Metrics
    roc_auc = roc_auc_score(y_test, y_prob)
    best_threshold, best_f1 = find_best_threshold(y_test, y_prob)

    # Best-threshold probabilities (IMPORTANT)
    best_probabilities = y_prob.tolist()

    return {
        "roc_auc": roc_auc,
        "best_f1": best_f1,
        "best_threshold": best_threshold,
        "best_probabilities": best_probabilities
    }


def select_champion():
    # Load test data
    test_df = pd.read_csv("data/preprocessed/test_processed.csv")
    X_test = test_df.drop(columns=["churn"])
    y_test = test_df["churn"]

    # Evaluate all models
    results = {
        "random_forest": evaluate_model(
            "artifacts/random_forest_model.pkl",
            X_test,
            y_test
        ),
        "lightgbm": evaluate_model(
            "artifacts/lightgbm_model.pkl",
            X_test,
            y_test
        ),
        "ensemble": evaluate_model(
            "artifacts/ensemble_model.pkl",
            X_test,
            y_test
        ),
        "stacking": evaluate_model(
            "artifacts/stacking_model.pkl",
            X_test,
            y_test
)

    }

    # Champion selection rule → best F1
    champion_name = max(results, key=lambda k: results[k]["best_f1"])

    champion_metrics = results[champion_name]
    champion_metrics["model_name"] = champion_name

    # Save ONLY champion metrics
    os.makedirs("reports", exist_ok=True)
    with open("reports/evaluation_metrics.json", "w") as f:
        json.dump(champion_metrics, f, indent=4)

    print("\n🏆 CHAMPION MODEL SELECTED 🏆")
    print(json.dumps(champion_metrics, indent=4))


if __name__ == "__main__":
    select_champion()
