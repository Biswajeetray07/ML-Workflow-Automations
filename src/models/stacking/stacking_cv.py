import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# Load training data
train_df = pd.read_csv("data/preprocessed/train_processed.csv")
X = train_df.drop(columns=["churn"])
y = train_df["churn"]

# Load base models
rf = joblib.load("artifacts/random_forest_model.pkl")
lgbm = joblib.load("artifacts/lightgbm_model.pkl")
xgb = joblib.load("artifacts/xgboost_model.pkl")

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# OOF predictions
oof_rf = np.zeros(len(X))
oof_lgbm = np.zeros(len(X))
oof_xgb = np.zeros(len(X))

for train_idx, val_idx in kf.split(X, y):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    rf.fit(X_train, y_train)
    lgbm.fit(X_train, y_train)
    xgb.fit(X_train, y_train)

    oof_rf[val_idx] = rf.predict_proba(X_val)[:, 1]
    oof_lgbm[val_idx] = lgbm.predict_proba(X_val)[:, 1]
    oof_xgb[val_idx] = xgb.predict_proba(X_val)[:, 1]

# Meta features
meta_X = np.column_stack([oof_rf, oof_lgbm, oof_xgb])

# Meta model
meta_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)

meta_model.fit(meta_X, y)

# CV F1 score
meta_preds = (meta_model.predict_proba(meta_X)[:, 1] >= 0.5).astype(int)
meta_f1 = f1_score(y, meta_preds)

print("✅ Stacking CV F1:", meta_f1)

# Save meta model
os.makedirs("artifacts", exist_ok=True)
joblib.dump(meta_model, "artifacts/stacking_meta_model.pkl")
