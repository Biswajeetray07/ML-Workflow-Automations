import numpy as np


class EnsembleModel:
    def __init__(self, rf_model, lgbm_model, weights):
        self.rf = rf_model
        self.lgbm = lgbm_model
        self.w_rf = weights["rf"]
        self.w_lgbm = weights["lgbm"]

    def predict_proba(self, X):
        rf_probs = self.rf.predict_proba(X)[:, 1]
        lgbm_probs = self.lgbm.predict_proba(X)[:, 1]
        probs = self.w_rf * rf_probs + self.w_lgbm * lgbm_probs
        return np.vstack([1 - probs, probs]).T

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
