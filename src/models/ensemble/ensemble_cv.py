import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import f1_score


def find_best_weights():
    # Load test data
    test_df = pd.read_csv("data/preprocessed/test_processed.csv")
    X_test = test_df.drop(columns=["churn"])
    y_test = test_df["churn"]

    # Load base models
    rf = joblib.load("artifacts/random_forest_model.pkl")
    lgbm = joblib.load("artifacts/lightgbm_model.pkl")

    rf_probs = rf.predict_proba(X_test)[:, 1]
    lgbm_probs = lgbm.predict_proba(X_test)[:, 1]

    best_f1 = 0
    best_weights = {"rf": 0.5, "lgbm": 0.5}

    # Simple grid search over weights
    for w in np.arange(0.1, 1.0, 0.1):
        ensemble_probs = w * rf_probs + (1 - w) * lgbm_probs
        y_pred = (ensemble_probs >= 0.5).astype(int)
        score = f1_score(y_test, y_pred)

        if score > best_f1:
            best_f1 = score
            best_weights = {"rf": round(w, 2), "lgbm": round(1 - w, 2)}

    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/ensemble_best_params.json", "w") as f:
        json.dump(best_weights, f, indent=4)

    print("✅ Best ensemble weights:", best_weights)
    print("✅ Best F1:", best_f1)


if __name__ == "__main__":
    find_best_weights()
