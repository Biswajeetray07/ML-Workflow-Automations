import os
import json
import joblib
import logging
import pandas as pd

from sklearn.ensemble import RandomForestClassifier


log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger("rf_model_training")
logger.setLevel(logging.DEBUG)

handler = logging.FileHandler(os.path.join(log_dir, "rf_model_training.log"))
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)


def train_random_forest():
    try:
        # Load processed data
        train_df = pd.read_csv("data/preprocessed/train_processed.csv")
        test_df = pd.read_csv("data/preprocessed/test_processed.csv")

        logger.debug("Processed data loaded")

        X_train = train_df.drop(columns=["churn"])
        y_train = train_df["churn"]

        with open("artifacts/rf_best_params.json", "r") as f:
            best_params = json.load(f)

        logger.debug(f"Loaded best RF params: {best_params}")

        # Add fixed parameters (not tuned)
        best_params.update({
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1
        })

        # Build model
        model = RandomForestClassifier(**best_params)

        # Train
        model.fit(X_train, y_train)
        logger.debug("Random Forest trained with best CV params")

        # Save model
        artifacts_path = "artifacts"
        os.makedirs(artifacts_path, exist_ok=True)

        joblib.dump(
            model,
            os.path.join(artifacts_path, "random_forest_model.pkl")
        )

        logger.debug("Random Forest model saved")

    except Exception as e:
        logger.error("Random Forest training failed: %s", e)
        raise


if __name__ == "__main__":
    train_random_forest()
