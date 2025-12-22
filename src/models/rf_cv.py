import os
import json
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

# Load data
train_df = pd.read_csv("data/preprocessed/train_processed.csv")
X = train_df.drop(columns=["churn"])
y = train_df["churn"]

# Base model
rf = RandomForestClassifier(
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Parameter space
param_dist = {
    "n_estimators": [200, 300, 400, 500],
    "max_depth": [8, 10, 12, 15, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 3, 5]
}

# Stratified CV
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Randomized Search
search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_dist,
    n_iter=20,
    scoring="f1",
    cv=cv,
    verbose=2,
    random_state=42,
    n_jobs=-1
)

search.fit(X, y)

# SAVE BEST PARAMS (THIS IS THE MISSING PIECE)
best_params = search.best_params_

artifacts_path = "artifacts"
os.makedirs(artifacts_path, exist_ok=True)

with open(os.path.join(artifacts_path, "rf_best_params.json"), "w") as f:
    json.dump(best_params, f, indent=4)

print("Best parameters saved to artifacts/rf_best_params.json")
print(best_params)

print("Best CV F1 score:")
print(search.best_score_)
