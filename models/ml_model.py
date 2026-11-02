"""
models/ml_model.py
ML branch: homology-aware XGBoost + explicit conformal sets + SHAP.

Fixes vs. the prototype
  * Homology features are now REALLY part of training AND inference:
      [PCA(ESM-2)]  +  top-k cosine similarities to labelled receptors
                    +  similarity-weighted class vote of those k neighbours (C values)
    For a training receptor the neighbours exclude itself AND its own group (family), so the
    feature distribution matches an orphan, whose labelled siblings are absent/distant.
    Inside CV the reference pool is only the training fold -> no label leakage.
  * Conformal calibration uses grouped out-of-fold probabilities and fails loudly (conformal.py).
  * Stratified/grouped splitting instead of `stratify=None`.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (XGB_PARAMS, MODEL_DIR, NUM_CLASSES, RANDOM_SEED, CONFORMAL_ALPHA, CV_FOLDS,
                    CV_REPEATS, HOMOLOGY_TOP_K, GPROTEIN_CLASSES)

XGB_PATH = MODEL_DIR / "ml_pipeline.pkl"
CONF_PATH = MODEL_DIR / "conformal.pkl"
SHAP_PATH = MODEL_DIR / "shap_explainer.pkl"


from models.similarity import centred_cos as _cos          # centred/scaled with the reference set


def homology_features(q_emb: np.ndarray, ref_emb: np.ndarray, ref_Y: np.ndarray,
                      q_groups: np.ndarray | None = None, ref_groups: np.ndarray | None = None,
                      exclude_self_idx: np.ndarray | None = None, top_k: int = HOMOLOGY_TOP_K) -> np.ndarray:
    """
    -> (N, top_k + C). Columns: sorted top-k similarities, then similarity-weighted class vote.
    q_groups/ref_groups: neighbours in the query's own group are masked (orphan-like setting).
    exclude_self_idx[i]: index in ref of the query itself (training rows), masked too.
    """
    s = _cos(q_emb, ref_emb)
    if q_groups is not None and ref_groups is not None:
        s[q_groups[:, None] == ref_groups[None, :]] = -np.inf
    if exclude_self_idx is not None:
        s[np.arange(len(s)), exclude_self_idx] = -np.inf
    k = min(top_k, ref_emb.shape[0] - 1)
    idx = np.argsort(-s, axis=1)[:, :k]
    top = np.take_along_axis(s, idx, 1)
    top_fin = np.where(np.isfinite(top), top, 0.0)
    w = np.clip(top_fin, 1e-6, None) ** 4                      # sharpen: close relatives dominate
    w = np.where(np.isfinite(top), w, 0.0)
    votes = np.einsum("nk,nkc->nc", w, ref_Y[idx] / np.maximum(ref_Y[idx].sum(2, keepdims=True), 1))
    votes = votes / np.maximum(votes.sum(1, keepdims=True), 1e-9)
    pad = np.zeros((len(q_emb), top_k - k))
    return np.concatenate([top_fin, pad, votes], axis=1).astype(np.float32)


class HomologyXGB:
    """ESM(PCA) + homology features -> XGBoost. fit/predict_proba always use the same recipe."""

    def __init__(self, n_pca: int = 32, params: dict | None = None):
        self.n_pca, self.params = n_pca, dict(XGB_PARAMS if params is None else params)
        self.pca = self.model = None
        self.classes_present: np.ndarray | None = None
        self.feature_names: list[str] = []

    def _features(self, emb, q_groups=None, self_idx=None):
        h = homology_features(emb, self.ref_emb, self.ref_Y, q_groups, self.ref_groups, self_idx)
        z = self.pca.transform(emb)
        return np.concatenate([z, h], axis=1).astype(np.float32)

    def fit(self, emb: np.ndarray, Y: np.ndarray, groups: np.ndarray):
        from sklearn.decomposition import PCA
        from xgboost import XGBClassifier
        self.ref_emb, self.ref_Y, self.ref_groups = emb.copy(), Y.copy(), groups.copy()
        nc = min(self.n_pca, emb.shape[0] - 1, emb.shape[1])
        self.pca = PCA(n_components=nc, random_state=RANDOM_SEED).fit(emb)
        X = self._features(emb, groups, np.arange(len(emb)))
        self.feature_names = ([f"esm_pc{i + 1}" for i in range(nc)] +
                              [f"hom_sim_top{i + 1}" for i in range(HOMOLOGY_TOP_K)] +
                              [f"hom_vote_{c}" for c in GPROTEIN_CLASSES])
        # expand multi-primary receptors into one row per primary class (weight 1/k)
        rows, ys, ws = [], [], []
        freq = Y.sum(0)
        cw = np.where(freq > 0, freq.sum() / (len(freq) * np.maximum(freq, 1)), 0)
        for i in range(len(Y)):
            cl = np.flatnonzero(Y[i] > 0)
            for c in cl:
                rows.append(i); ys.append(c); ws.append(cw[c] / len(cl))
        rows, ys, ws = np.array(rows), np.array(ys), np.array(ws)
        self.classes_present = np.unique(ys)
        remap = {c: j for j, c in enumerate(self.classes_present)}
        yy = np.array([remap[c] for c in ys])
        p = {k: v for k, v in self.params.items() if k not in ("n_estimators",)}
        n_est = self.params.get("n_estimators", 300)
        p.update(max_depth=min(self.params.get("max_depth", 5), 3))   # small data -> shallow trees
        self.model = XGBClassifier(n_estimators=n_est, objective="multi:softprob",
                                   eval_metric="mlogloss", min_child_weight=1, reg_lambda=5.0, **p)
        self.model.fit(X[rows], yy, sample_weight=ws, verbose=False)
        return self

    def predict_proba(self, emb: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
        X = self._features(emb, groups)
        pp = np.zeros((len(emb), NUM_CLASSES))
        if len(self.classes_present) == 1:
            pp[:, self.classes_present[0]] = 1.0
        else:
            pp[:, self.classes_present] = self.model.predict_proba(X)
        return pp

    def features_for(self, emb, groups=None):
        return self._features(emb, groups)


def ml_cv_fit_predict(emb, Y, groups, **kw):
    def fp(tr, te):
        m = HomologyXGB(**kw).fit(emb[tr], Y[tr], groups[tr])
        return m.predict_proba(emb[te])
    return fp


# ── SHAP ──────────────────────────────────────────────────────────────────────

def build_shap_explainer(pipe: HomologyXGB):
    import shap
    return shap.TreeExplainer(pipe.model)


def top_shap_features(explainer, pipe: HomologyXGB, emb_row: np.ndarray, pred_class: int, top_k: int = 5):
    x = pipe.features_for(emb_row.reshape(1, -1))
    sv = explainer.shap_values(x)
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)                              # (1, D, C)
    sv = np.asarray(sv)
    j = int(np.searchsorted(pipe.classes_present, pred_class)) if pred_class in pipe.classes_present else 0
    vals = sv[0, :, min(j, sv.shape[-1] - 1)] if sv.ndim == 3 else sv[0]
    order = np.argsort(-np.abs(vals))[:top_k]
    return [{"feature": pipe.feature_names[i], "shap_value": float(vals[i])} for i in order]


# ── Training / inference ─────────────────────────────────────────────────────

def run_ml_training(emb: np.ndarray, Y: np.ndarray, groups: np.ndarray,
                    Y_secondary: np.ndarray | None = None, alpha: float = CONFORMAL_ALPHA,
                    quick: bool = False, save: bool = True):
    """Returns (pipeline, conformal, shap_explainer, report). Raises if conformal can't be trusted."""
    from models.evaluation import cross_validate, baseline_majority, baseline_knn
    from models.conformal import ConformalSets, coverage_check, assert_coverage

    reps = 1 if quick else CV_REPEATS
    cv = cross_validate(ml_cv_fit_predict(emb, Y, groups), Y, groups, Y_secondary, CV_FOLDS, reps)
    report = {"cv": cv["metrics"], "baselines": {
        "majority": cross_validate(baseline_majority(Y), Y, groups, Y_secondary, CV_FOLDS, reps)["metrics"],
        "knn3_cosine": cross_validate(baseline_knn(emb, Y, 3), Y, groups, Y_secondary, CV_FOLDS, reps)["metrics"]}}
    m = cv["metrics"]
    print(f"[ML] grouped-CV top1={m['top1_hit']:.3f} macro-F1={m.get('macro_f1', float('nan')):.3f} "
          f"(kNN macro-F1={report['baselines']['knn3_cosine'].get('macro_f1', float('nan')):.3f})")

    conf = ConformalSets(alpha).calibrate(cv["oof"], Y)          # raises if too few labels
    report["conformal"] = coverage_check(cv["oof"], Y, groups, alpha)
    print(f"[Conformal] qhat={conf.qhat:.3f}  empirical coverage={report['conformal']['coverage_mean']:.3f} "
          f"(target {1 - alpha:.2f})  mean set size={report['conformal']['mean_set_size']:.2f}")
    assert_coverage(report["conformal"])

    pipe = HomologyXGB().fit(emb, Y, groups)
    expl = build_shap_explainer(pipe)
    if save:
        joblib.dump(pipe, XGB_PATH)
        joblib.dump(conf, CONF_PATH)
        joblib.dump(expl, SHAP_PATH)
        (MODEL_DIR / "ml_cv_report.json").write_text(json.dumps(report, indent=2, default=float))
    report["_oof"] = cv["oof"]
    return pipe, conf, expl, report


def predict_orphan(emb: np.ndarray, pipe: HomologyXGB, conf):
    proba = pipe.predict_proba(emb)
    return proba.argmax(1), proba, conf.predict_sets(proba)


def confidence_score(proba: np.ndarray) -> np.ndarray:
    return proba.max(axis=1)


def load_models():
    return joblib.load(XGB_PATH), joblib.load(CONF_PATH), (joblib.load(SHAP_PATH) if SHAP_PATH.exists() else None)
