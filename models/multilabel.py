"""
models/multilabel.py

THIS IS THE PIPELINE'S PRIMARY OUTPUT. One independent head per G protein family, so a receptor can
be flagged for several - which is what the biology does: 29 of the 184 labelled receptors have more
than one primary coupling, and one has all four. It is also the only view in which G12/13 exists,
because no receptor has G12/13 as its ONLY primary coupling and a top-1 argmax therefore can never
emit it (models/evaluation.py, primary_class / metrics).
Against the assay data on the orphans the flags overlap 26 of 28 receptors, top-1 24 and the
conformal set 25, with none missed by all three - but that is NOT a quality ranking: per family
named, top-1 is the most efficient, and the conformal set's 25 is not above chance (evidence_table.py
and the README carry the permutation test). The case for this module being primary is structural, not
that number. Report these numbers; report top-1 beside them as a convenience, never alone.

The heads are CALIBRATED: class_weight='balanced' leaves the raw scores far from the base rate
(ECE 0.19-0.36 before calibration), so FamilyHeads.calibrate fits a per-family isotonic map on the
out-of-fold scores and flagging uses an FPR-controlled threshold instead of Youden. See
models/family_calibration.py for the measurement and config.FAMILY_FLAG_MAX_FPR for the budget.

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
from config import (MODEL_DIR, GPROTEIN_CLASSES, NUM_CLASSES, RANDOM_SEED,
                    FAMILY_FLAG_MAX_FPR)

HEADS_PATH = MODEL_DIR / "family_heads.pkl"


def coupling_positives(Y, Ys, Yexp) -> np.ndarray:
    return np.clip(Y + Ys + Yexp, 0, 1).astype(np.float32)


class FamilyHeads:
    def __init__(self, C: float = 0.3, min_pos: int = 3):
        self.C, self.min_pos = C, min_pos
        self.sc, self.models, self.prior, self.thresholds = None, {}, None, {}
        self.calibrators = {}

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

    def calibrate(self, oof: np.ndarray, P: np.ndarray, min_each: int = 8):
        """Fit a per-family isotonic map on OUT-OF-FOLD scores.

        The raw heads use class_weight='balanced', so their scores are deliberately not calibrated to
        the base rate; models/family_calibration.py measured ECE 0.19-0.36. Isotonic must be fitted on
        out-of-fold scores, never on in-sample ones - on training scores it would be near-perfect and
        useless. Isotonic is monotone, so AUROC and the permutation-null comparison are unchanged by
        it; only the probability scale and the thresholds move.
        """
        from sklearn.isotonic import IsotonicRegression
        self.calibrators = {}
        for c in range(P.shape[1]):
            y = (P[:, c] > 0).astype(float)
            if y.sum() >= min_each and (1.0 - y).sum() >= min_each:
                self.calibrators[c] = IsotonicRegression(
                    out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof[:, c], y)
        return self

    def apply_calibration(self, raw: np.ndarray) -> np.ndarray:
        """Map raw head scores through the fitted isotonic maps (identity where none was fitted)."""
        out = np.asarray(raw, dtype=float).copy()
        for c, iso in self.calibrators.items():
            out[:, c] = iso.predict(out[:, c])
        return out

    def predict_proba(self, X: np.ndarray, calibrated: bool = True) -> np.ndarray:
        """Calibrated per-family probabilities. calibrated=False returns the raw head scores, which
        is what multilabel_cv needs from a fold-fitted head (it has no calibrators yet anyway)."""
        Z = self.sc.transform(X)
        out = np.tile(self.prior, (len(X), 1)).astype(float)
        for c, m in self.models.items():
            out[:, c] = m.predict_proba(Z)[:, 1]
        return self.apply_calibration(out) if calibrated else out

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
        # The threshold that FLAGS: the highest-TPR point whose out-of-fold FPR is within the
        # declared config.FAMILY_FLAG_MAX_FPR. Youden maximises TPR-FPR and ignores the base rate,
        # which is how Gq/11 and G12/13 ended up with flags at their own prevalence.
        ok = np.flatnonzero(fpr <= FAMILY_FLAG_MAX_FPR)
        t_ctl = None
        if len(ok):
            kc = int(ok[np.argmax(tpr[ok])])
            if np.isfinite(thr[kc]) and tpr[kc] > 0:
                t_ctl = float(thr[kc])
        if t_ctl is not None:
            predc = oof[:, c] >= t_ctl
            prec_c = float((predc & y).sum() / max(predc.sum(), 1))
            tpr_c, fpr_c = float(tpr[kc]), float(fpr[kc])
        else:
            prec_c = tpr_c = fpr_c = float("nan")
        out[name] = {"n_pos": int(y.sum()), "prevalence": float(y.mean()), "auroc": auc,
                     "fpr_controlled_threshold": t_ctl, "max_fpr": FAMILY_FLAG_MAX_FPR,
                     "tpr_at_fpr": tpr_c, "fpr_at_fpr": fpr_c, "precision_at_fpr": prec_c,
                     "enrichment_at_fpr": float(prec_c / y.mean()) if t_ctl is not None else float("nan"),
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
    """m: the metrics dict. Pass mlab['metrics_calibrated'] to see the operating point actually used."""
    lines = [f"{'family':<8}{'n_pos':>6}{'prev':>7}{'AUROC':>8}{'null95':>8}{'AP':>7}{'AP/prev':>9}"
             f"{'thr':>7}{'TPR':>6}{'FPR':>6}{'prec':>6}{'enrich':>8}"]
    for k, v in m.items():
        flag = "" if v["auroc"] > v["auroc_null95"] else "  [NOT above chance: not flagged]"
        t = v.get("fpr_controlled_threshold")
        if t is None and v["auroc"] > v["auroc_null95"]:
            flag = f"  [no threshold keeps FPR <= {v.get('max_fpr', float('nan')):.2f}: not flagged]"
        lines.append(f"{k:<8}{v['n_pos']:>6}{v['prevalence']:>7.2f}{v['auroc']:>8.2f}{v['auroc_null95']:>8.2f}"
                     f"{v['ap']:>7.2f}{v['ap_lift']:>9.2f}"
                     f"{(t if t is not None else float('nan')):>7.2f}{v.get('tpr_at_fpr', float('nan')):>6.2f}"
                     f"{v.get('fpr_at_fpr', float('nan')):>6.2f}{v.get('precision_at_fpr', float('nan')):>6.2f}"
                     f"{v.get('enrichment_at_fpr', float('nan')):>8.2f}{flag}")
    lines.append(f"thr = the threshold whose out-of-fold FPR is within config.FAMILY_FLAG_MAX_FPR, at the "
                 f"highest TPR available there (it replaced a Youden threshold, which ignores the base "
                 f"rate); prec = precision at thr; enrich = prec / prevalence, and enrich <= 1 means the "
                 f"flag says nothing beyond the base rate.")
    return "\n".join(lines)


def fit_heads(X: np.ndarray, P: np.ndarray, Y: np.ndarray, G: np.ndarray, n_splits: int, repeats: int):
    """Grouped CV, final fit on all labelled receptors, isotonic calibration, flagging thresholds.

    A family is FLAGGED for an orphan only if (a) its CV AUROC exceeds its own permutation null and
    (b) the orphan's CALIBRATED score clears the threshold whose out-of-fold false-positive rate is
    within config.FAMILY_FLAG_MAX_FPR. Families without CV signal, or with no threshold that keeps
    any true positives inside that FPR budget, are never flagged.

    Order matters: the isotonic maps are fitted on the out-of-fold scores, and the thresholds are then
    read off the CALIBRATED out-of-fold scores - which is the same scale predict_proba returns, so
    downstream comparisons stay valid.

    Which AUROC to quote: the RAW one, from mlab['metrics']. Isotonic is monotone and so preserves
    the ranking, but it maps scores onto plateaus, and those ties shift roc_auc_score slightly (here
    Gs 0.81 -> 0.83, G12/13 0.71 -> 0.76). That shift is an artefact of tie handling, not better
    ranking, so the raw figure is the honest one for "does this family rank above its null"; the
    calibrated metrics are for the operating point. -> (heads, multilabel_cv result)
    """
    mlab = multilabel_cv(X, P, Y, G, n_splits, repeats)
    heads = FamilyHeads().fit(X, P)
    heads.calibrate(mlab["oof"], P)
    cal = heads.apply_calibration(mlab["oof"])
    mlab["oof_calibrated"] = cal
    mlab["metrics_calibrated"] = _family_metrics(cal, P)
    heads.thresholds, heads.unflagged = {}, []
    for c, name in enumerate(GPROTEIN_CLASSES):
        raw, m = mlab["metrics"].get(name), mlab["metrics_calibrated"].get(name)
        above_null = bool(raw and raw["auroc"] > raw["auroc_null95"])
        t = m.get("fpr_controlled_threshold") if m else None
        if above_null and t is not None:
            heads.thresholds[c] = t
        else:
            heads.unflagged.append(name)
    heads.cv_metrics = mlab["metrics"]
    heads.cv_metrics_calibrated = mlab["metrics_calibrated"]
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
        # metrics_calibrated, not metrics: the thresholds stored on `heads` live on the calibrated
        # scale, so printing the raw-scale table here showed a different (meaningless) threshold -
        # Gi/o read 1.00 while the one actually in use is 0.86.
        print(format_multilabel(mlab["metrics_calibrated"]))
        print("flagged families (CV AUROC above null):", [GPROTEIN_CLASSES[c] for c in heads.thresholds],
              "| never flagged:", heads.unflagged)
        print(f"-> {HEADS_PATH}  (run `python predict_orphans.py` to refresh family_candidates)")
    else:
        # No --refit, so nothing is calibrated here: this is the RAW-scale report. The thresholds in
        # it are not the ones the pipeline flags with; run --refit (or see outputs/cv_summary.json ->
        # multilabel.families_calibrated) for those.
        print("RAW-scale report (no calibration fitted; thresholds here are not the ones in use):")
        print(format_multilabel(multilabel_cv(st["no_embs"], P, st["Y"], st["groups"], CV_FOLDS, CV_REPEATS)["metrics"]))
