import os
import json
import joblib
import logging
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ---------------- Logging ----------------
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger("model_evaluation")
logger.setLevel(logging.DEBUG)

handler = logging.FileHandler(os.path.join(log_dir, "model_evaluation.log"))
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)


# ---------------- Threshold Tuning ----------------
def find_best_threshold(y_true, y_prob):
    thresholds = np.arange(0.1, 0.9, 0.05)
    best_threshold = 0.5
    best_f1 = 0

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        score = f1_score(y_true, y_pred)

        if score > best_f1:
            best_f1 = score
            best_threshold = t

    return best_threshold, best_f1


# ---------------- Evaluation ----------------
def evaluate_model(model_path, test_data_path):
    try:
        # Load model
        model = joblib.load(model_path)
        logger.debug("Model loaded successfully")

        # Load test data
        test_df = pd.read_csv(test_data_path)
        X_test = test_df.drop(columns=["churn"])
        y_test = test_df["churn"]

        # Predictions
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred_default = model.predict(X_test)

        # Metrics at default threshold (0.5)
        roc_auc = roc_auc_score(y_test, y_prob)
        f1_default = f1_score(y_test, y_pred_default)
        cm_default = confusion_matrix(y_test, y_pred_default)

        # Threshold tuning
        best_threshold, best_f1 = find_best_threshold(y_test, y_prob)
        y_pred_best = (y_prob >= best_threshold).astype(int)
        cm_best = confusion_matrix(y_test, y_pred_best)

        # Print reports
        print("\n📊 Classification Report (Default Threshold = 0.5)")
        print(classification_report(y_test, y_pred_default))

        print(f"\n🎯 Best Threshold Found: {best_threshold}")
        print("📊 Classification Report (Optimized Threshold)")
        print(classification_report(y_test, y_pred_best))

        # Save metrics
        metrics = {
            "roc_auc": roc_auc,
            "f1_default_threshold": f1_default,
            "best_threshold": best_threshold,
            "best_f1_at_threshold": best_f1,
            "confusion_matrix_default": cm_default.tolist(),
            "confusion_matrix_best": cm_best.tolist()
        }

        reports_path = "reports"
        os.makedirs(reports_path, exist_ok=True)

        with open(os.path.join(reports_path, "evaluation_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=4)

        logger.debug("Evaluation metrics saved successfully")

        return metrics

    except Exception as e:
        logger.error("Evaluation failed: %s", e)
        raise


# ---------------- Run ----------------
if __name__ == "__main__":
    evaluate_model(
        model_path="artifacts/random_forest_model.pkl",
        test_data_path="data/preprocessed/test_processed.csv"
    )
