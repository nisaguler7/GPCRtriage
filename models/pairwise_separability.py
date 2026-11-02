"""
models/pairwise_separability.py
Which G protein families does the representation actually separate?

    python -m models.pairwise_separability                 # 3 CV repeats
    python -m models.pairwise_separability --repeats 10 --boot 2000

Why this exists
  The headline metric is a 4-way top-1 / macro-F1, which averages one separation that may be easy
  over others that are hard - and over one, G12/13, that is impossible: no receptor has it as its
  only primary coupling, so it is neither a top-1 output nor part of macro-F1 (see
  models/evaluation.py, metrics()). A single pooled number therefore cannot say what was learned.
  Gentile et al. (JACS Au 2026, doi:10.1021/jacsau.6c00851) report 97.3 % / 90.9 % for Gi/o vs Gs
  from structure networks, so the Gs-vs-Gi/o row here is the directly comparable figure - with the
  obvious caveat that they classify experimental complexes and this classifies sequence.

Declared before running
  * Receptor set per pair: receptors whose ONLY primary coupling is one of the two classes. Using
    multi-primary receptors would put the same receptor on both sides of the question.
  * Model: the reference recipe - StandardScaler + class-weighted logistic regression - on the same
    representation, with the same family-grouped splitter, folds, repeats and seed as every other
    number in this project. No expansion is needed here: the subsets are single-primary by
    construction.
  * Metrics: AUROC with a family-level bootstrap interval and its own permutation null; balanced
    accuracy at 0.5; the same AUROC restricted to the hardest quartile by distance to the nearest
    out-of-fold relative (the orphan case, see HOMOLOGY_STRATA_RULE); and, for comparison, what the
    existing 4-way model achieves on the same pair, scored as p(a)/(p(a)+p(b)) from its saved
    out-of-fold probabilities. A dedicated head is only worth having if it beats that.
  * G12/13 cannot appear: it has 0 single-primary receptors. That absence is reported, not hidden.

Output: outputs/pairwise_separability.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_DIR, GPROTEIN_CLASSES, CV_FOLDS, CV_REPEATS, RANDOM_SEED

OOF_PATH = OUTPUT_DIR / "oof_axes.npz"
OUT_PATH = OUTPUT_DIR / "pairwise_separability.json"
MIN_PER_CLASS = 8


def pair_subset(Y: np.ndarray, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    """-> (indices into Y, y) where y == 1 for class `a`. Single-primary receptors only."""
    ia, ib = GPROTEIN_CLASSES.index(a), GPROTEIN_CLASSES.index(b)
    single = Y.sum(1) == 1
    ma, mb = single & (Y[:, ia] > 0), single & (Y[:, ib] > 0)
    idx = np.flatnonzero(ma | mb)
    return idx, ma[idx].astype(int)


def _oof_binary(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                n_splits: int, repeats: int) -> np.ndarray:
    """Out-of-fold P(class a) from the reference logistic recipe on the same grouped splitter."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from models.evaluation import grouped_splits

    Y2 = np.zeros((len(y), 2))
    Y2[np.arange(len(y)), y] = 1.0                  # column 1 = class a, for the stratifier
    acc, cnt = np.zeros(len(y)), np.zeros(len(y))
    for _, tr, te in grouped_splits(Y2, groups, n_splits, repeats):
        if len(np.unique(y[tr])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
        lr.fit(sc.transform(X[tr]), y[tr])
        p = lr.predict_proba(sc.transform(X[te]))[:, list(lr.classes_).index(1)]
        acc[te] += p
        cnt[te] += 1
    if (cnt == 0).any():
        raise RuntimeError(f"{int((cnt == 0).sum())} receptor(s) never held out; too few groups")
    return acc / cnt


def _auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def _boot_ci(y, s, groups, n_boot, seed):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ug}
    vals = []
    for _ in range(n_boot):
        ix = np.concatenate([members[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if len(np.unique(y[ix])) == 2:
            vals.append(_auroc(y[ix], s[ix]))
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def _null95(y, s, n_perm, seed):
    rng = np.random.default_rng(seed)
    return float(np.percentile([_auroc(rng.permutation(y), s) for _ in range(n_perm)], 95))


def main(a):
    from sklearn.metrics import balanced_accuracy_score
    from data.feature_engineering import load_feature_store

    if not OOF_PATH.exists():
        raise SystemExit(f"{OOF_PATH} not found. Run train.py first.")
    z = np.load(OOF_PATH)
    Y, groups = z["Y"], z["groups"]
    nn = z["nn_sim"] if "nn_sim" in z else None
    ref_axis = a.axis if f"oof_{a.axis}" in z else None

    st = load_feature_store()
    X = st["no_embs"]
    if len(X) != len(Y):
        raise SystemExit(f"feature store has {len(X)} labelled receptors, {OOF_PATH.name} has {len(Y)}")

    single = (Y.sum(1) == 1)
    counts = {c: int((single & (Y[:, i] > 0)).sum()) for i, c in enumerate(GPROTEIN_CLASSES)}
    usable = [c for c, n in counts.items() if n >= MIN_PER_CLASS]
    excluded = {c: n for c, n in counts.items() if n < MIN_PER_CLASS and Y[:, GPROTEIN_CLASSES.index(c)].any()}
    print(f"[pairs] representation {st['repr']}  |  single-primary counts {counts}")
    if excluded:
        print(f"[pairs] excluded (fewer than {MIN_PER_CLASS} single-primary receptors): {excluded} "
              "- these classes cannot be separated pairwise at all, which is itself the finding")

    rows = {}
    print(f"\n{'pair':<18}{'n':>6}{'AUROC':>8}{'[95% family bootstrap]':>26}{'null95':>8}"
          f"{'balAcc':>8}{'hardQ':>7}{'4-way':>8}")
    for ca, cb in itertools.combinations(usable, 2):
        idx, y = pair_subset(Y, ca, cb)
        g = groups[idx]
        s = _oof_binary(X[idx], y, g, CV_FOLDS, a.repeats)
        au = _auroc(y, s)
        ci = _boot_ci(y, s, g, a.boot, RANDOM_SEED)
        nl = _null95(y, s, a.perm, RANDOM_SEED)
        ba = float(balanced_accuracy_score(y, (s >= 0.5).astype(int)))

        hard = float("nan")
        if nn is not None:
            q1 = np.quantile(nn[idx], 0.25)
            m = nn[idx] <= q1
            if len(np.unique(y[m])) == 2:
                hard = _auroc(y[m], s[m])

        four = float("nan")
        if ref_axis:
            oof = z[f"oof_{ref_axis}"][idx]
            pa, pb = oof[:, GPROTEIN_CLASSES.index(ca)], oof[:, GPROTEIN_CLASSES.index(cb)]
            four = _auroc(y, pa / np.maximum(pa + pb, 1e-12))

        key = f"{ca} vs {cb}"
        rows[key] = {"n": int(len(idx)), f"n_{ca}": int(y.sum()), f"n_{cb}": int((1 - y).sum()),
                     "auroc": au, "auroc_ci95": ci, "auroc_null95": nl, "above_null": bool(au > nl),
                     "balanced_accuracy": ba, "auroc_hardest_quartile": hard,
                     "auroc_4way_restriction": four,
                     "dedicated_beats_4way": bool(au > four) if four == four else None}
        print(f"{key:<18}{len(idx):>6}{au:>8.3f}{f'[{ci[0]:.3f}, {ci[1]:.3f}]':>26}{nl:>8.3f}"
              f"{ba:>8.3f}{hard:>7.3f}{four:>8.3f}")

    out = {"representation": st["repr"], "esm_model": st["esm_model"], "reference_axis": ref_axis,
           "repeats": a.repeats, "bootstrap": a.boot, "permutations": a.perm,
           "single_primary_counts": counts, "classes_excluded": excluded, "pairs": rows,
           "note": ("Receptors whose ONLY primary coupling is one of the two classes. '4-way' is the "
                    "existing multi-class model scored on the same pair as p(a)/(p(a)+p(b)) from its "
                    "saved out-of-fold probabilities; a dedicated head earns its place only by "
                    "beating it. 'hardQ' is the lower quartile by distance to the nearest "
                    "out-of-fold relative - the orphan case.")}
    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, default=float))

    print("\nreading the table")
    for k, r in rows.items():
        verdict = "above its null" if r["above_null"] else "NOT above its null"
        cmp = ("n/a" if r["dedicated_beats_4way"] is None else
               ("a dedicated head helps" if r["dedicated_beats_4way"] else
                "the 4-way model already does this as well or better"))
        print(f"  {k:<18} {verdict}; {cmp}")
    print(f"\n-> {OUT_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=CV_REPEATS)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--perm", type=int, default=400)
    p.add_argument("--axis", default="lr", help="4-way axis to compare against (from oof_axes.npz)")
    main(p.parse_args())
