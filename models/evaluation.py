"""
models/evaluation.py
One evaluation harness shared by every model (baselines, MLP, MAML, XGBoost).

Why grouped CV: receptors of the same family are near-duplicates in ESM space. A random
split lets a model memorise a family and look good (leakage); an orphan, by definition,
has no labelled sibling of that kind. Folds are therefore split BY GROUP (GPCRdb family
slug, or sequence-similarity cluster when family is unknown).

Why several metrics: with ~4 imbalanced classes accuracy rewards the majority class, so
we report macro-F1 and balanced accuracy next to it, plus the majority/kNN/logistic
baselines. A deep model that does not beat these is not "learning".

Why homology strata: grouped CV removes family leakage but still POOLS receptors that have a
distant relative in the training fold with those that have a near one. Orphans are the first
kind, so the pooled score flatters the real use case. homology_stratified() reports the same
metrics split by distance to the nearest out-of-fold relative (HOMOLOGY_STRATA_RULE).
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Callable

import warnings

import numpy as np

# Rare classes (e.g. G12/13) are absent from some held-out folds; scoring is unaffected.
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (RANDOM_SEED, GPROTEIN_CLASSES, CV_FOLDS, CV_REPEATS,
                    PSEUDO_LABEL_SIM_THRESHOLD)


def make_groups(embeddings: np.ndarray, families: list[str] | None = None,
                cos_threshold: float = 0.80) -> np.ndarray:
    """Group id per receptor: family label where known, else single-linkage ESM cluster."""
    n = len(embeddings)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        parent[find(a)] = find(b)

    # Mean-pooled ESM vectors share a large common offset (raw cosine ~0.9+ for ANY pair), which
    # makes single-linkage merge everything into one group. Centre (and z-score) first.
    c = embeddings - embeddings.mean(0, keepdims=True)
    c = c / (embeddings.std(0, keepdims=True) + 1e-6)
    e = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
    sims = e @ e.T
    for i in range(n):
        for j in range(i + 1, n):
            if sims[i, j] >= cos_threshold:
                union(i, j)
    if families is not None:
        by_fam: dict[str, int] = {}
        for i, f in enumerate(families):
            if f:
                if f in by_fam:
                    union(i, by_fam[f])
                else:
                    by_fam[f] = i
    roots = [find(i) for i in range(n)]
    _, groups = np.unique(roots, return_inverse=True)
    if len(np.unique(groups)) < 10:
        raise RuntimeError(f"make_groups produced only {len(np.unique(groups))} group(s) for {n} receptors; "
                           "grouped CV would be meaningless. Check family labels / cos_threshold.")
    return groups


def primary_class(Y: np.ndarray) -> np.ndarray:
    """A single representative class per receptor, for STRATIFICATION ONLY.

    np.argmax breaks ties by the LOWEST index, so for a multi-primary receptor this silently picks
    whichever of its classes comes first in GPROTEIN_CLASSES. Never use it as a training target:
    G12/13 is last in that list and all 11 of its receptors are multi-primary, so argmax assigns it
    to 0 receptors and a model trained on this output cannot predict it at all. Training targets go
    through expand_primary() (hard, weighted rows) or a soft target (models/dl_model.py).
    """
    return Y.argmax(axis=1)


def expand_primary(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multi-hot primaries -> one row per (receptor, primary class) with weight 1/k.

    -> (row_index_into_Y, class_index, sample_weight). A receptor with primaries {Gq/11, G12/13}
    contributes two rows of weight 0.5 instead of one Gq/11 row, so every class it couples to is
    actually presented to a single-label learner. models/ml_model.py has used this recipe all along;
    this is the shared version so the logistic axis matches it.

    What this does NOT fix: a class that never occurs ALONE can still never win a softmax argmax,
    because some co-occurring class always carries at least as much target mass plus its own
    single-primary examples. For such a class (G12/13 here) report the per-family head
    (models/multilabel.py), not top-1 - see the note in metrics().
    """
    rows, cls, w = [], [], []
    for i in range(len(Y)):
        c = np.flatnonzero(Y[i] > 0)
        for k in c:
            rows.append(i)
            cls.append(int(k))
            w.append(1.0 / len(c))
    return np.asarray(rows, int), np.asarray(cls, int), np.asarray(w, float)


def grouped_splits(Y: np.ndarray, groups: np.ndarray, n_splits: int, repeats: int,
                   seed: int = RANDOM_SEED):
    """Yield (repeat, train_idx, test_idx) with groups never shared across the split."""
    from sklearn.model_selection import StratifiedGroupKFold
    y = primary_class(Y)
    n_splits = min(n_splits, len(np.unique(groups)))
    for r in range(repeats):
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for tr, te in skf.split(np.zeros(len(y)), y, groups):
            yield r, tr, te


def metrics(probs: np.ndarray, Y: np.ndarray, Y_secondary: np.ndarray | None = None) -> dict:
    """
    probs: (N, C) predicted distribution.  Y: (N, C) multi-hot primary couplings.
    top1_hit      = argmax is one of the receptor's PRIMARY couplings
    top1_any_hit  = argmax is a primary OR secondary coupling (lenient)
    macro_f1/bal_acc are computed on receptors with exactly one primary class, and macro_f1 is
    averaged ONLY over the classes that have such a receptor - `macro_f1_classes` names them and
    `classes_without_single_primary` names the rest. A class in the second list cannot be produced by
    a top-1 argmax at all (nothing ever makes it the single right answer), so its per-class row below
    will read recall 0 / n_predicted 0 no matter how well the class is actually predicted; the
    per-family heads in models/multilabel.py are the right place to report it.
    """
    from sklearn.metrics import f1_score, balanced_accuracy_score
    pred = probs.argmax(1)
    hit = Y[np.arange(len(Y)), pred] > 0
    out = {"n": int(len(Y)), "top1_hit": float(hit.mean())}
    if Y_secondary is not None:
        anyhit = (Y + Y_secondary)[np.arange(len(Y)), pred] > 0
        out["top1_any_hit"] = float(anyhit.mean())
    single = Y.sum(1) == 1
    if single.sum() >= 2:
        ys, ps = Y[single].argmax(1), pred[single]
        # macro-F1 is averaged over the classes that HAVE a single-primary receptor, and the label
        # set is pinned so that spurious predictions of an absent class cost the real classes their
        # recall instead of adding a phantom 0 to the average. This was implicit before: with G12/13
        # absent from `single` (all 11 of its receptors are multi-primary), "macro-F1 over 4 classes"
        # was in fact over 3, and a model that tried to predict G12/13 would have been penalised
        # twice. macro_f1_classes says what was actually averaged; report it with the number.
        present = np.unique(ys)
        out["macro_f1"] = float(f1_score(ys, ps, average="macro", labels=present, zero_division=0))
        out["bal_acc"] = float(balanced_accuracy_score(ys, ps))
        out["macro_f1_classes"] = [GPROTEIN_CLASSES[c] for c in present]
        out["macro_f1_n_classes"] = int(len(present))
        out["classes_without_single_primary"] = [
            GPROTEIN_CLASSES[c] for c in range(Y.shape[1]) if Y[:, c].any() and c not in present]
    per_class = {}
    ys_s, ps_s = (Y[single].argmax(1), pred[single]) if single.sum() else (np.array([], int), np.array([], int))
    for c, name in enumerate(GPROTEIN_CLASSES):
        pos = Y[:, c] > 0
        if pos.any():
            n_pred = int((ps_s == c).sum())
            tp = int(((ps_s == c) & (ys_s == c)).sum())
            rec = float((pred[pos] == c).mean())
            prec = float(tp / n_pred) if n_pred else float("nan")
            f1 = float(2 * prec * rec / (prec + rec)) if n_pred and (prec + rec) > 0 else 0.0
            per_class[name] = {"n": int(pos.sum()), "recall_top1": rec, "precision": prec, "f1": f1,
                               "n_predicted": n_pred}
    cm = np.zeros((len(GPROTEIN_CLASSES), len(GPROTEIN_CLASSES)), int)
    for t, p_ in zip(ys_s, ps_s):
        cm[t, p_] += 1
    out["confusion"] = {"labels": list(GPROTEIN_CLASSES), "rows": "true", "cols": "predicted",
                        "matrix": cm.tolist(), "note": "receptors with exactly one primary class"}
    out["per_class"] = per_class
    return out


def format_per_class(m: dict) -> str:
    """Readable per-class precision/recall/F1 + confusion matrix for the console and the paper."""
    pc, cm = m.get("per_class", {}), m.get("confusion")
    excl = set(m.get("classes_without_single_primary", []))
    lines = [f"{'class':<8}{'n':>5}{'recall':>9}{'precision':>11}{'F1':>7}{'n_pred':>8}"]
    for k, v in pc.items():
        prec = "  n/a" if v["precision"] != v["precision"] else f"{v['precision']:.2f}"
        lines.append(f"{k:<8}{v['n']:>5}{v['recall_top1']:>9.2f}{prec:>11}{v['f1']:>7.2f}"
                     f"{v['n_predicted']:>8}{'   *' if k in excl else ''}")
    if excl:
        lines.append(f"  * {', '.join(sorted(excl))}: no receptor has this as its ONLY primary class, so it is "
                     f"outside macro-F1 (averaged over {m.get('macro_f1_n_classes', '?')} classes: "
                     f"{', '.join(m.get('macro_f1_classes', []))}) and cannot be a top-1 output. "
                     "Report the per-family head for it, not top-1.")
    if cm:
        lab = cm["labels"]
        lines.append("confusion (rows = true, cols = predicted): " + "  ".join(f"{x:>6}" for x in lab))
        for name, row in zip(lab, cm["matrix"]):
            lines.append(f"  {name:<8}" + "  ".join(f"{v:>6}" for v in row))
    return "\n".join(lines)


def cross_validate(fit_predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
                   Y: np.ndarray, groups: np.ndarray,
                   Y_secondary: np.ndarray | None = None,
                   n_splits: int = 5, repeats: int = 3, seed: int = RANDOM_SEED) -> dict:
    """
    fit_predict(train_idx, test_idx) -> (len(test_idx), C) probabilities.
    Returns {'oof': (N,C) mean over repeats, 'metrics': ..., 'fold_hits': [...]}.
    """
    N, C = Y.shape
    acc = np.zeros((N, C))
    cnt = np.zeros(N)
    per_repeat: dict[int, list] = {}
    for r, tr, te in grouped_splits(Y, groups, n_splits, repeats, seed):
        p = fit_predict(tr, te)
        acc[te] += p
        cnt[te] += 1
        per_repeat.setdefault(r, []).append((te, p))
    oof = acc / np.maximum(cnt, 1)[:, None]
    # metric spread across repeats (each repeat gives one full out-of-fold prediction)
    reps = []
    for r, parts in per_repeat.items():
        pr = np.zeros((N, C))
        for te, p in parts:
            pr[te] = p
        reps.append(metrics(pr, Y, Y_secondary))
    summary = metrics(oof, Y, Y_secondary)
    for key in ("top1_hit", "macro_f1", "bal_acc"):
        vals = [m[key] for m in reps if key in m]
        if vals:
            summary[key + "_repeat_mean"] = float(np.mean(vals))
            summary[key + "_repeat_sd"] = float(np.std(vals))
    return {"oof": oof, "metrics": summary}


def permutation_null(oof: np.ndarray, Y: np.ndarray, n_perm: int = 300, seed: int = RANDOM_SEED) -> dict:
    """
    95th percentile of macro-F1 / top-1 obtained when the SAME out-of-fold predictions are scored
    against randomly permuted labels. An axis must exceed this to get any fusion weight - beating the
    majority class alone is not enough (a random predictor already beats it on macro-F1).
    """
    rng = np.random.default_rng(seed)
    f1s, hits = [], []
    for _ in range(n_perm):
        m = metrics(oof, Y[rng.permutation(len(Y))])
        f1s.append(m.get("macro_f1", 0.0))
        hits.append(m["top1_hit"])
    return {"macro_f1_null95": float(np.percentile(f1s, 95)), "top1_null95": float(np.percentile(hits, 95))}


# ── Homology strata (what the axis does when there is no close relative) ──────

HOMOLOGY_STRATA_RULE = (
    "Receptors are stratified by the highest centred cosine to the labelled receptors of the fold that "
    "held them out (their nearest out-of-fold relative). The cuts are QUANTILES of that similarity, not "
    "absolute values: far_half / near_half at the median, plus hardest_quartile (the bottom 25 %). The "
    "far / hardest stratum IS the orphan scenario - an orphan has no labelled sibling - so that number, "
    "not the pooled one, is what the axis delivers in use; a pooled score can look healthy while the "
    "far stratum sits at chance. NOTE the strata overlap by design (hardest_quartile is a subset of "
    "far_half), so their n's do not add up to the total. "
    "An absolute cut was tried first and was useless: grouped CV removes a receptor's whole family, so "
    "in CV essentially nobody is above PSEUDO_LABEL_SIM_THRESHOLD and the split degenerated to one "
    "stratum. That constant is reported below as context only (n_below_threshold) and is never a cut."
)
MIN_STRATUM = 8          # below this a stratum is reported but not tested against the permutation null


def nn_similarity_oof(X: np.ndarray, Y: np.ndarray, groups: np.ndarray,
                      n_splits: int = CV_FOLDS, repeats: int = CV_REPEATS,
                      seed: int = RANDOM_SEED) -> np.ndarray:
    """
    (N,) highest centred cosine of each receptor to the TRAINING receptors of the fold that held it
    out, averaged over repeats.  Uses grouped_splits with the same n_splits/repeats/seed, so the values
    line up row-for-row with the out-of-fold predictions of cross_validate() called the same way.
    Reference statistics come from the training fold only (models/similarity.py), so nothing leaks.
    Folds are split by family, so even a high value here means "closest relative in ANOTHER family".
    """
    from models.similarity import centred_cos
    acc, cnt = np.zeros(len(Y)), np.zeros(len(Y))
    for _, tr, te in grouped_splits(Y, groups, n_splits, repeats, seed):
        acc[te] += centred_cos(X[te], X[tr]).max(1)
        cnt[te] += 1
    return acc / np.maximum(cnt, 1)


def _stratum(oof: np.ndarray, Y: np.ndarray, Y_secondary: np.ndarray | None,
             mask: np.ndarray, nn_sim: np.ndarray, n_perm: int) -> dict:
    out = metrics(oof[mask], Y[mask], None if Y_secondary is None else Y_secondary[mask])
    out["nn_sim_mean"] = float(nn_sim[mask].mean())
    out["nn_sim_range"] = [float(nn_sim[mask].min()), float(nn_sim[mask].max())]
    if int(mask.sum()) >= MIN_STRATUM:
        null = permutation_null(oof[mask], Y[mask], n_perm=n_perm)
        out["null95_macro_f1"] = null["macro_f1_null95"]
        out["null95_top1"] = null["top1_null95"]
        out["above_null"] = bool(out.get("macro_f1", 0.0) > null["macro_f1_null95"])
    else:
        out["above_null"] = None
        out["note"] = f"fewer than {MIN_STRATUM} receptors: not tested against the permutation null"
    return out


def homology_stratified(oof: np.ndarray, Y: np.ndarray, nn_sim: np.ndarray,
                        Y_secondary: np.ndarray | None = None,
                        threshold: float = PSEUDO_LABEL_SIM_THRESHOLD,
                        n_perm: int = 200) -> dict:
    """One axis' out-of-fold predictions split by distance to the nearest labelled relative.
    See HOMOLOGY_STRATA_RULE. Each stratum is tested against its OWN permutation null, because a
    smaller stratum has a higher null - a far-stratum macro-F1 is only meaningful against that bar."""
    nn_sim = np.asarray(nn_sim, dtype=float)
    med, q1 = float(np.median(nn_sim)), float(np.quantile(nn_sim, 0.25))
    masks = {"hardest_quartile": nn_sim <= q1,     # subset of far_half: the least-supported receptors
             "far_half": nn_sim <= med, "near_half": nn_sim > med}
    return {"rule": HOMOLOGY_STRATA_RULE, "median_nn_sim": med, "q1_nn_sim": q1,
            "threshold_context_only": float(threshold), "n_total": int(len(nn_sim)),
            "n_below_threshold": int((nn_sim < threshold).sum()),
            "strata": {k: _stratum(oof, Y, Y_secondary, m, nn_sim, n_perm)
                       for k, m in masks.items() if m.any()}}


def format_strata(d: dict) -> str:
    """Readable stratum table for the console and the paper."""
    lines = [f"nearest out-of-fold relative: median centred cosine {d['median_nn_sim']:.3f}, "
             f"lower quartile {d['q1_nn_sim']:.3f}  (context: {d['n_below_threshold']}/{d['n_total']} "
             f"below the {d['threshold_context_only']:.2f} constant - not a cut here)",
             "strata overlap by design: hardest_quartile is a subset of far_half",
             f"{'stratum':<17}{'n':>5}{'nn_sim':>9}{'top1':>8}{'macroF1':>9}{'null95':>9}{'':>4}verdict"]
    for k, s in d["strata"].items():
        f1, null = s.get("macro_f1", float("nan")), s.get("null95_macro_f1", float("nan"))
        verdict = ("not tested" if s["above_null"] is None
                   else ("> null95" if s["above_null"] else "NOT above chance"))
        lines.append(f"{k:<17}{s['n']:>5}{s['nn_sim_mean']:>9.3f}{s['top1_hit']:>8.3f}"
                     f"{f1:>9.3f}{null:>9.3f}{'':>4}{verdict}")
    return "\n".join(lines)


# ── Baselines (the bar a "learned" model must clear) ──────────────────────────

def baseline_majority(Y: np.ndarray):
    def fp(tr, te):
        prior = Y[tr].sum(0)
        prior = prior / prior.sum()
        return np.tile(prior, (len(te), 1))
    return fp


def baseline_knn(X: np.ndarray, Y: np.ndarray, k: int = 3):
    from models.similarity import centred_cos

    def fp(tr, te):
        s = centred_cos(X[te], X[tr])
        idx = np.argsort(-s, axis=1)[:, :k]
        w = np.take_along_axis(s, idx, 1).clip(min=1e-6)
        votes = np.einsum("nk,nkc->nc", w, Y[tr][idx])
        return votes / np.maximum(votes.sum(1, keepdims=True), 1e-9)
    return fp


def baseline_logreg(X: np.ndarray, Y: np.ndarray, C: float = 0.5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def fp(tr, te):
        # expand_primary, not primary_class: argmax would drop every multi-primary receptor's
        # later classes and G12/13 would never be a target (see primary_class's docstring)
        ri, y, sw = expand_primary(Y[tr])
        sc = StandardScaler().fit(X[tr])
        n_cls = Y.shape[1]
        probs = np.zeros((len(te), n_cls))
        present = np.unique(y)
        if len(present) == 1:
            probs[:, present[0]] = 1.0
            return probs
        lr = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        lr.fit(sc.transform(X[tr])[ri], y, sample_weight=sw)
        probs[:, lr.classes_] = lr.predict_proba(sc.transform(X[te]))
        return probs
    return fp
