import os
import json
import pandas as pd

from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

# Load training data
train_df = pd.read_csv("data/preprocessed/train_processed.csv")
X = train_df.drop(columns=["churn"])
y = train_df["churn"]

# Base XGBoost model
xgb = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    use_label_encoder=False,
    random_state=42,
    n_jobs=-1
)

# Hyperparameter space
param_dist = {
    "n_estimators": [200, 300, 400, 500],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.7, 0.8, 0.9],
    "gamma": [0, 0.1, 0.2],
    "min_child_weight": [1, 3, 5]
}

# Stratified CV
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Randomized Search
search = RandomizedSearchCV(
    estimator=xgb,
    param_distributions=param_dist,
    n_iter=25,
    scoring="f1",
    cv=cv,
    verbose=2,
    random_state=42,
    n_jobs=-1
)

search.fit(X, y)

best_params = search.best_params_

# Save best params
os.makedirs("artifacts", exist_ok=True)
with open("artifacts/xgb_best_params.json", "w") as f:
    json.dump(best_params, f, indent=4)

print("Best XGBoost parameters saved")
print(best_params)
print("Best CV F1 score:", search.best_score_)
