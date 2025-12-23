import os
import json
import joblib

from src.models.ensemble.ensemble_model import EnsembleModel


def train_ensemble():
    rf = joblib.load("artifacts/random_forest_model.pkl")
    lgbm = joblib.load("artifacts/lightgbm_model.pkl")

    with open("artifacts/ensemble_best_params.json") as f:
        weights = json.load(f)

    ensemble = EnsembleModel(rf, lgbm, weights)

    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(ensemble, "artifacts/ensemble_model.pkl")

    print("✅ Ensemble model saved")


if __name__ == "__main__":
    train_ensemble()
