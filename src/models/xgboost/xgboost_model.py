import os
import json
import joblib
import pandas as pd

from xgboost import XGBClassifier

def train_xgboost():
    # Load processed data
    train_df = pd.read_csv("data/preprocessed/train_processed.csv")

    X_train = train_df.drop(columns=["churn"])
    y_train = train_df["churn"]

    # Load best hyperparameters
    with open("artifacts/xgb_best_params.json", "r") as f:
        best_params = json.load(f)

    # Add fixed parameters
    best_params.update({
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "use_label_encoder": False,
        "random_state": 42,
        "n_jobs": -1
    })

    # Train model
    model = XGBClassifier(**best_params)
    model.fit(X_train, y_train)

    # Save model
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(model, "artifacts/xgboost_model.pkl")

    print("XGBoost model trained and saved")


if __name__ == "__main__":
    train_xgboost()
