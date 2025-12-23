import os
import joblib

from src.models.stacking.stacking_model_def import StackingModel


def build_stacking_model():
    rf = joblib.load("artifacts/random_forest_model.pkl")
    lgbm = joblib.load("artifacts/lightgbm_model.pkl")
    xgb = joblib.load("artifacts/xgboost_model.pkl")
    meta = joblib.load("artifacts/stacking_meta_model.pkl")

    model = StackingModel(rf, lgbm, xgb, meta)

    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(model, "artifacts/stacking_model.pkl")

    print("✅ Stacking model saved")


if __name__ == "__main__":
    build_stacking_model()
