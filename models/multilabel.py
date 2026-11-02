"""
models/multilabel.py

THIS IS THE PIPELINE'S PRIMARY OUTPUT. One independent head per G protein family, so a receptor can
be flagged for several - which is what the biology does: 29 of the 184 labelled receptors have more
than one primary coupling, and one has all four. It is also the only view in which G12/13 exists,
because no receptor has G12/13 as its ONLY primary coupling and a top-1 argmax therefore can never
emit it (models/evaluation.py, primary_class / metrics).
Measured against the assay data on the orphans, the family flags overlap 26 of 28 receptors where
the top-1 argmax manages 24 and the conformal set 25, and no receptor is missed by all three
(evidence_table.py). Report these numbers; report top-1 beside them as a convenience, never alone.

Multi-label "family heads": one independent binary classifier per G protein family
(does this receptor couple to Gs? Gi/o? Gq/11? G12/13?). A receptor can couple to several families, so
the single-label argmax used elsewhere throws information away and can never rank a rare family such as
G12/13 above the dominant one. Here every family gets its own probability, evaluated by AUROC and
average precision (AP) against the family's prevalence, in the same family-grouped cross-validation.

Positives ("coupling-positive") = GtoPdb primary OR GtoPdb secondary OR experimental support
(>= 2 independent laboratories, data/experimental_support_labels.csv). Everything else is "no coupling
observed", NOT proof of non-coupling; AP/AUROC are therefore conservative.
"""
from __future__ import annotations
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import MODEL_DIR, GPROTEIN_CLASSES, NUM_CLASSES, RANDOM_SEED

HEADS_PATH = MODEL_DIR / "family_heads.pkl"


def coupling_positives(Y, Ys, Yexp) -> np.ndarray:
    return np.clip(Y + Ys + Yexp, 0, 1).astype(np.float32)


class FamilyHeads:
    def __init__(self, C: float = 0.3, min_pos: int = 3):
        self.C, self.min_pos = C, min_pos
        self.sc, self.models, self.prior, self.thresholds = None, {}, None, {}

    def fit(self, X: np.ndarray, P: np.ndarray):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        self.prior = P.mean(0)
        self.models = {}
        for c in range(P.shape[1]):
            y = P[:, c] > 0
            if y.sum() >= self.min_pos and (~y).sum() >= self.min_pos:
                m = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")
                self.models[c] = m.fit(Z, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = self.sc.transform(X)
        out = np.tile(self.prior, (len(X), 1)).astype(float)
        for c, m in self.models.items():
            out[:, c] = m.predict_proba(Z)[:, 1]
        return out

    def save(self, path: Path = HEADS_PATH):
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path = HEADS_PATH) -> "FamilyHeads":
        return joblib.load(path)


def _family_metrics(oof: np.ndarray, P: np.ndarray, n_perm: int = 200) -> dict:
    from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
    rng = np.random.default_rng(RANDOM_SEED)
    out = {}
    for c, name in enumerate(GPROTEIN_CLASSES):
        y = P[:, c] > 0
        if y.sum() < 2 or (~y).sum() < 2:
            continue
        auc = float(roc_auc_score(y, oof[:, c]))
        ap = float(average_precision_score(y, oof[:, c]))
        null = [roc_auc_score(rng.permutation(y), oof[:, c]) for _ in range(n_perm)]
        # F1-optimal threshold on the out-of-fold scores (reported with its precision / recall)
        order = np.unique(oof[:, c])
        best = (0.0, 0.5, 0.0, 0.0)
        for t in order:
            pred = oof[:, c] >= t
            tp = int((pred & y).sum())
            if tp == 0:
                continue
            pr, rc = tp / pred.sum(), tp / y.sum()
            f1 = 2 * pr * rc / (pr + rc)
            if f1 > best[0]:
                best = (f1, float(t), float(pr), float(rc))
        # Youden threshold (max TPR - FPR): independent of prevalence, so it never degenerates to "everyone is positive"
        fpr, tpr, thr = roc_curve(y, oof[:, c])
        j = tpr - fpr
        k = int(np.argmax(j))
        tj = float(thr[k]) if np.isfinite(thr[k]) and j[k] > 0 else None
        if tj is not None:
            predj = oof[:, c] >= tj
            prec_j = float((predj & y).sum() / max(predj.sum(), 1))
        else:
            prec_j = float("nan")
        out[name] = {"n_pos": int(y.sum()), "prevalence": float(y.mean()), "auroc": auc,
                     "youden_threshold": tj, "tpr_at_youden": float(tpr[k]), "fpr_at_youden": float(fpr[k]),
                     "precision_at_youden": prec_j, "enrichment_at_youden": float(prec_j / y.mean()) if tj is not None else float("nan"),
                     "auroc_null95": float(np.percentile(null, 95)), "ap": ap,
                     "ap_lift": float(ap / y.mean()), "threshold": best[1], "f1_at_threshold": best[0],
                     "precision_at_threshold": best[2], "recall_at_threshold": best[3]}
    return out


def multilabel_cv(X: np.ndarray, P: np.ndarray, Y_primary: np.ndarray, groups: np.ndarray,
                  n_splits: int = 5, repeats: int = 3) -> dict:
    """Grouped CV (same splitter as every other model). -> {'oof': (N,C), 'metrics': {family: {...}}}"""
    from models.evaluation import grouped_splits
    acc, cnt = np.zeros(P.shape), np.zeros(len(P))
    for _, tr, te in grouped_splits(Y_primary, groups, n_splits, repeats):
        acc[te] += FamilyHeads().fit(X[tr], P[tr]).predict_proba(X[te])
        cnt[te] += 1
    oof = acc / np.maximum(cnt, 1)[:, None]
    return {"oof": oof, "metrics": _family_metrics(oof, P)}


def format_multilabel(m: dict) -> str:
    lines = [f"{'family':<8}{'n_pos':>6}{'prev':>7}{'AUROC':>8}{'null95':>8}{'AP':>7}{'AP/prev':>9}"
             f"{'thrJ':>7}{'TPR':>6}{'FPR':>6}{'prec':>6}{'enrich':>8}"]
    for k, v in m.items():
        flag = "" if v["auroc"] > v["auroc_null95"] else "  [NOT above chance: not flagged]"
        tj = v.get("youden_threshold")
        lines.append(f"{k:<8}{v['n_pos']:>6}{v['prevalence']:>7.2f}{v['auroc']:>8.2f}{v['auroc_null95']:>8.2f}"
                     f"{v['ap']:>7.2f}{v['ap_lift']:>9.2f}"
                     f"{(tj if tj is not None else float('nan')):>7.2f}{v.get('tpr_at_youden', float('nan')):>6.2f}"
                     f"{v.get('fpr_at_youden', float('nan')):>6.2f}{v.get('precision_at_youden', float('nan')):>6.2f}"
                     f"{v.get('enrichment_at_youden', float('nan')):>8.2f}{flag}")
    lines.append("thrJ = Youden threshold (max TPR-FPR) on out-of-fold scores; prec = precision at thrJ; "
                 "enrich = prec / prevalence (>1 means the flag is enriched over the base rate)")
    return "\n".join(lines)


def fit_heads(X: np.ndarray, P: np.ndarray, Y: np.ndarray, G: np.ndarray, n_splits: int, repeats: int):
    """Grouped CV, final fit on all labelled receptors, candidate thresholds. A family is FLAGGED for an orphan
    only if its CV AUROC exceeds the permutation null (95th percentile) and the orphan's score reaches the
    Youden threshold; families without CV signal are never flagged. -> (heads, multilabel_cv result)"""
    mlab = multilabel_cv(X, P, Y, G, n_splits, repeats)
    heads = FamilyHeads().fit(X, P)
    heads.thresholds, heads.unflagged = {}, []
    for c, name in enumerate(GPROTEIN_CLASSES):
        m = mlab["metrics"].get(name)
        if m and m["auroc"] > m["auroc_null95"] and m.get("youden_threshold") is not None:
            heads.thresholds[c] = m["youden_threshold"]
        else:
            heads.unflagged.append(name)
    heads.cv_metrics = mlab["metrics"]
    return heads, mlab


if __name__ == "__main__":
    # quick report without the full training run:  python -m models.multilabel
    # refit only the family heads + thresholds (no retraining of the other axes): python -m models.multilabel --refit
    import argparse
    import json
    from data.feature_engineering import load_feature_store
    from config import CV_FOLDS, CV_REPEATS, OUTPUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true")
    a = ap.parse_args()
    st = load_feature_store()
    P = coupling_positives(st["Y"], st["Ys"], st["Yexp"])
    print("positives per family:", dict(zip(GPROTEIN_CLASSES, P.sum(0).astype(int).tolist())),
          "| of which experimental-only:", int(((st["Yexp"] > 0) & ((st["Y"] + st["Ys"]) == 0)).sum()))
    if a.refit:
        rj = OUTPUT_DIR / "representation.json"
        if rj.exists():
            tr = json.loads(rj.read_text())
            if tr["repr"] != st["repr"]:
                raise SystemExit(f"Models were trained with representation '{tr['repr']}' but this run uses "
                                 f"'{st['repr']}'. Set $env:AGENTGPCR_REPR='{tr['repr']}'.")
        # import the module under its package name: a FamilyHeads object built inside `python -m` would be
        # pickled as __main__.FamilyHeads and could not be loaded by predict_orphans.py
        from models import multilabel as _ml
        heads, mlab = _ml.fit_heads(st["no_embs"], P, st["Y"], st["groups"], CV_FOLDS, CV_REPEATS)
        heads.save()
        print(format_multilabel(mlab["metrics"]))
        print("flagged families (CV AUROC above null):", [GPROTEIN_CLASSES[c] for c in heads.thresholds],
              "| never flagged:", heads.unflagged)
        print(f"-> {HEADS_PATH}  (run `python predict_orphans.py` to refresh family_candidates)")
    else:
        print(format_multilabel(multilabel_cv(st["no_embs"], P, st["Y"], st["groups"], CV_FOLDS, CV_REPEATS)["metrics"]))
