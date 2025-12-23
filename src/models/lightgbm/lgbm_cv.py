import os
import json
import pandas as pd
import numpy as np

from lightgbm import LGBMClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

# Load data
train_df = pd.read_csv("data/preprocessed/train_processed.csv")
X = train_df.drop(columns=["churn"])
y = train_df["churn"]

# Base model
lgbm = LGBMClassifier(
    objective="binary",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Hyperparameter space
param_dist = {
    "n_estimators": [200, 300, 500, 700],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "num_leaves": [15, 31, 63],
    "max_depth": [-1, 8, 12, 15],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.7, 0.8, 0.9]
}

# Stratified CV
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Randomized Search
search = RandomizedSearchCV(
    estimator=lgbm,
    param_distributions=param_dist,
    n_iter=20,
    scoring="f1",
    cv=cv,
    verbose=2,
    random_state=42,
    n_jobs=-1
)

search.fit(X, y)

# Save best params
best_params = search.best_params_

artifacts_path = "artifacts"
os.makedirs(artifacts_path, exist_ok=True)

with open(os.path.join(artifacts_path, "lgbm_best_params.json"), "w") as f:
    json.dump(best_params, f, indent=4)

print("Best LightGBM params saved to artifacts/lgbm_best_params.json")
print(best_params)

print("Best CV F1 score:")
print(search.best_score_)
