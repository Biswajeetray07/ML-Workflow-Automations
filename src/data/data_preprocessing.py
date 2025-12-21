import os
import logging
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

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

def preprocess_df():
    """
    Builds preprocessing pipeline (NO fitting here).
    """
    try:
        logger.debug("Building preprocessing pipeline")

        numerical_features = [
            "credit_score", "age", "tenure",
            "balance", "products_number", "estimated_salary"
        ]

        categorical_features = ["country", "gender"]
        binary_features = ["credit_card", "active_member"]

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

        preprocessor = ColumnTransformer([
            ("num", num_pipeline, numerical_features),
            ("cat", cat_pipeline, categorical_features),
            ("bin", "passthrough", binary_features)
        ])

        return preprocessor

    except Exception as e:
        logger.error("Failed to build preprocessing pipeline: %s", e)
        raise



def main():
    try:
        # Load data
        train_data = pd.read_csv('./data/raw/train.csv')
        test_data = pd.read_csv('./data/raw/test.csv')
        logger.debug("Data loaded successfully")

        # Separate target
        y_train = train_data['churn']
        X_train = train_data.drop(columns=['churn', 'customer_id'])

        y_test = test_data['churn']
        X_test = test_data.drop(columns=['churn', 'customer_id'])

        # Build preprocessor
        preprocessor = preprocess_df()

        # Fit on train, transform both
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        # Save preprocessor
        artifacts_path = "artifacts"
        os.makedirs(artifacts_path, exist_ok=True)
        joblib.dump(preprocessor, os.path.join(artifacts_path, "preprocessor.pkl"))

        logger.debug("Preprocessor saved successfully")

        # Convert to DataFrame
        feature_names = preprocessor.get_feature_names_out()

        train_processed_df = pd.DataFrame(X_train_processed, columns=feature_names)
        test_processed_df = pd.DataFrame(X_test_processed, columns=feature_names)

        # Add target back
        train_processed_df["churn"] = y_train.values
        test_processed_df["churn"] = y_test.values

        # Save processed data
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
