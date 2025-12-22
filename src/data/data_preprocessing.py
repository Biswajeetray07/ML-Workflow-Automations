import os
import logging
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin


# =========================
# Logging setup
# =========================
log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger('data_preprocessing')
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
file_handler = logging.FileHandler(os.path.join(log_dir, 'data_preprocessing.log'))

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)


# =========================
# Feature Engineering
# =========================
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom feature engineering for Bank Churn dataset.
    """

    def fit(self, X, y=None):
        self.balance_median_ = np.median(X["balance"])
        return self

    def transform(self, X):
        X = X.copy()

        X["balance_to_salary_ratio"] = (
            X["balance"] / (X["estimated_salary"] + 1)
        )

        X["products_per_tenure"] = (
            X["products_number"] / (X["tenure"] + 1)
        )

        X["is_high_value_customer"] = (
            X["balance"] > self.balance_median_
        ).astype(int)

        X["inactive_but_rich"] = (
            (X["active_member"] == 0) &
            (X["balance"] > self.balance_median_)
        ).astype(int)

        return X


# =========================
# Preprocessing Pipeline
# =========================
def preprocess_df():
    """
    Builds preprocessing + feature engineering pipeline.
    NO fitting happens here.
    """
    try:
        logger.debug("Building preprocessing + feature engineering pipeline")

        numerical_features = [
            "credit_score", "age", "tenure",
            "balance", "products_number", "estimated_salary",
            "balance_to_salary_ratio",
            "products_per_tenure"
        ]

        categorical_features = ["country", "gender"]

        binary_features = [
            "credit_card", "active_member",
            "is_high_value_customer",
            "inactive_but_rich"
        ]

        num_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        cat_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ))
        ])

        preprocessor = Pipeline(steps=[
            ("feature_engineering", FeatureEngineer()),
            ("column_transformer", ColumnTransformer([
                ("num", num_pipeline, numerical_features),
                ("cat", cat_pipeline, categorical_features),
                ("bin", "passthrough", binary_features)
            ]))
        ])

        return preprocessor

    except Exception as e:
        logger.error("Failed to build pipeline: %s", e)
        raise


# =========================
# Main execution
# =========================
def main():
    try:
        train_data = pd.read_csv('./data/raw/train.csv')
        test_data = pd.read_csv('./data/raw/test.csv')
        logger.debug("Data loaded successfully")

        y_train = train_data['churn']
        X_train = train_data.drop(columns=['churn', 'customer_id'])

        y_test = test_data['churn']
        X_test = test_data.drop(columns=['churn', 'customer_id'])

        preprocessor = preprocess_df()

        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        # Save preprocessor
        artifacts_path = "artifacts"
        os.makedirs(artifacts_path, exist_ok=True)
        joblib.dump(preprocessor, os.path.join(artifacts_path, "preprocessor.pkl"))

        logger.debug("Preprocessor saved successfully")

        feature_names = preprocessor.named_steps[
            "column_transformer"
        ].get_feature_names_out()

        train_processed_df = pd.DataFrame(X_train_processed, columns=feature_names)
        test_processed_df = pd.DataFrame(X_test_processed, columns=feature_names)

        train_processed_df["churn"] = y_train.values
        test_processed_df["churn"] = y_test.values

        data_path = os.path.join('./data', 'preprocessed')
        os.makedirs(data_path, exist_ok=True)

        train_processed_df.to_csv(
            os.path.join(data_path, "train_processed.csv"), index=False
        )
        test_processed_df.to_csv(
            os.path.join(data_path, "test_processed.csv"), index=False
        )

        logger.debug("Processed datasets saved successfully")

    except Exception as e:
        logger.error("Preprocessing pipeline failed: %s", e)
        print(f"Error: {e}")


if __name__ == '__main__':
    main()
