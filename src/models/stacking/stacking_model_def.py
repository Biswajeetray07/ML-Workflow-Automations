import numpy as np

class StackingModel:
    def __init__(self, rf, lgbm, xgb, meta_model):
        self.rf = rf
        self.lgbm = lgbm
        self.xgb = xgb
        self.meta = meta_model

    def predict_proba(self, X):
        rf_p = self.rf.predict_proba(X)[:, 1]
        lgbm_p = self.lgbm.predict_proba(X)[:, 1]
        xgb_p = self.xgb.predict_proba(X)[:, 1]

        meta_X = np.column_stack([rf_p, lgbm_p, xgb_p])
        probs = self.meta.predict_proba(meta_X)[:, 1]

        return np.vstack([1 - probs, probs]).T

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
