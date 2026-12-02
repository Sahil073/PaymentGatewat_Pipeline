import numpy as np
from xgboost import XGBClassifier

class XGBModel:
    """Works on integer row ids of one time-sorted frame, so the same code serves baseline and graph-feature runs."""
    def __init__(self, X, y, feats, n_estimators=300, name="xgb"):
        self.X, self.y, self.feats, self.n_estimators, self.name = X, y, list(feats), n_estimators, name
        self.m = None
    def fit(self, idx, seed=0):
        self.m = XGBClassifier(n_estimators=self.n_estimators, max_depth=6, learning_rate=0.08, subsample=0.8,
                               colsample_bytree=0.8, scale_pos_weight=3.0, tree_method="hist", n_jobs=-1,
                               eval_metric="aucpr", random_state=seed)
        self.m.fit(self.X[idx], self.y[idx]); return self
    def predict(self, idx):
        return self.m.predict_proba(self.X[idx])[:, 1]
    def contribs(self, idx):
        """Exact TreeSHAP values (XGBoost's built-in). Last column = bias."""
        import xgboost as xgb
        return self.m.get_booster().predict(xgb.DMatrix(self.X[idx], feature_names=self.feats), pred_contribs=True)
    def on_frame(self, X):
        c = XGBModel(X, self.y, self.feats, self.n_estimators, self.name); c.m = self.m; return c
