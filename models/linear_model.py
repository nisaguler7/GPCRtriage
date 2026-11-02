"""
models/linear_model.py
Standardised, class-balanced logistic regression on ESM-2 embeddings, kept as its own fusion axis ("lr").
Reason: on grouped CV this simple model beat the MLP, so it must be able to contribute (and be reported
as the reference model) instead of being only a baseline.
"""
from __future__ import annotations
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import MODEL_DIR, NUM_CLASSES

LR_PATH = MODEL_DIR / "logreg_axis.pkl"


class LogRegAxis:
    def __init__(self, C: float = 0.5):
        self.C, self.sc, self.lr = C, None, None

    def fit(self, X: np.ndarray, Y: np.ndarray):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from models.evaluation import expand_primary
        self.sc = StandardScaler().fit(X)
        self.lr = LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced")
        # One weighted row per (receptor, primary class). Y.argmax(1) would resolve a multi-primary
        # receptor to whichever class comes first in GPROTEIN_CLASSES, which left G12/13 - last in
        # that list and never a receptor's only primary - with zero training rows.
        ri, y, sw = expand_primary(Y)
        self.lr.fit(self.sc.transform(X)[ri], y, sample_weight=sw)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = np.zeros((len(X), NUM_CLASSES))
        p[:, self.lr.classes_] = self.lr.predict_proba(self.sc.transform(X))
        return p

    def save(self, path: Path = LR_PATH):
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path = LR_PATH) -> "LogRegAxis":
        return joblib.load(path)
