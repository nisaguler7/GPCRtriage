"""
models/family_specific.py
Should every G protein family use the same receptor representation?  In the region ablation different families
favoured different regions (e.g. ICL2 for Gq/11, TM6in for G12/13).  This module tests, by nested
cross-validation, whether choosing the representation PER FAMILY beats one shared representation.

    python -m models.family_specific                  # 5 outer repeats, 2 inner repeats

Procedure inside every outer training set (test receptors are never touched):
  1. every selectable candidate (see models/region_ablation.py; the negative control is excluded) is scored by an
     inner family-grouped CV: out-of-fold AUROC of each family head;
  2. shared      = candidate with the highest mean AUROC over the four families
     family-spec = for each family, the candidate with the highest AUROC of that family
     (ties go to the earlier, simpler candidate);
  3. the heads are refitted on the whole outer training set and scored on the outer test receptors.
Compared on the same outer splits: whole sequence | fixed ICL2+TM5in+TM6in (its regions were chosen after the full-data
ablation, so it stays optimistic) | shared (nested) | family-specific (nested).

Decision rule (fixed in advance): family-specific is adopted for a family only if its mean outer AUROC exceeds the
shared (nested) one by more than one SD of the paired difference over the outer repeats, otherwise the shared
representation is kept for that family.
Output: outputs/family_specific.json
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_DIR, CV_FOLDS, GPROTEIN_CLASSES, RANDOM_SEED

FIXED = "ICL2+TM5in+TM6in"
RULE = ("family-specific is adopted for a family only if its mean outer AUROC exceeds the shared (nested) AUROC by "
        "more than one SD of the paired difference over outer repeats; otherwise the shared representation is kept")


def inner_auroc(X, P, Y, G, tr, repeats):
    """Family-grouped CV inside the training receptors -> {family index: out-of-fold AUROC}."""
    from sklearn.metrics import roc_auc_score
    from models.evaluation import grouped_splits
    from models.multilabel import FamilyHeads
    Xt, Pt, Yt, Gt = X[tr], P[tr], Y[tr], G[tr]
    acc, cnt = np.zeros(Pt.shape), np.zeros(len(Pt))
    for _, a, b in grouped_splits(Yt, Gt, CV_FOLDS, repeats):
        acc[b] += FamilyHeads().fit(Xt[a], Pt[a]).predict_proba(Xt[b])
        cnt[b] += 1
    oof = acc / np.maximum(cnt, 1)[:, None]
    out = {}
    for c in range(Pt.shape[1]):
        y = Pt[:, c] > 0
        out[c] = float(roc_auc_score(y, oof[:, c])) if y.sum() >= 2 and (~y).sum() >= 2 else 0.5
    return out


def choose(A: np.ndarray, names: list[str]):
    """A: (n_candidates, n_families) inner AUROC. -> (shared candidate, [per-family candidates])"""
    shared = names[int(np.argmax(A.mean(1)))]
    per_family = [names[int(np.argmax(A[:, c]))] for c in range(A.shape[1])]
    return shared, per_family


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", type=int, default=5)
    ap.add_argument("--inner", type=int, default=2)
    a = ap.parse_args()

    import os
    from sklearn.metrics import roc_auc_score, average_precision_score
    from data.feature_engineering import load_feature_store, region_vectors
    from models.evaluation import grouped_splits
    from models.multilabel import coupling_positives, FamilyHeads
    from models.region_ablation import build_candidates, CONTROL
    # Set, not popped: this script chooses a representation per family, so it must start from the
    # unmodified store regardless of what the default representation is.
    os.environ["AGENTGPCR_REPR"] = "whole"
    st = load_feature_store()
    reg = region_vectors()
    if not reg:
        raise SystemExit("No region vectors in the feature store (see models.region_ablation).")
    li, Y, Ys, G = st["label_idx"], st["Y"], st["Ys"], st["groups"]
    P = coupling_positives(Y, Ys, st["Yexp"])
    X = {k: v[li] for k, v in build_candidates(st, reg).items() if k != CONTROL}
    names = list(X)
    N, C = P.shape
    methods = ["whole", "fixed", "shared", "family"]
    oof = {m: [np.zeros((N, C)) for _ in range(a.outer)] for m in methods}
    picks_shared, picks_family = Counter(), defaultdict(Counter)
    n_outer = a.outer * CV_FOLDS
    print(f"[family-specific] {len(names)} candidates | outer {a.outer} x {CV_FOLDS} | inner {a.inner} repeats", flush=True)
    done = 0
    for r, tr, te in grouped_splits(Y, G, CV_FOLDS, a.outer, seed=RANDOM_SEED + 2000):
        rows = [inner_auroc(X[k], P, Y, G, tr, a.inner) for k in names]
        A = np.array([[row[c] for c in range(C)] for row in rows])
        shared, per_fam = choose(A, names)
        picks_shared[shared] += 1
        for c, k in enumerate(per_fam):
            picks_family[GPROTEIN_CLASSES[c]][k] += 1
        cache = {}

        def pred(k):
            if k not in cache:
                cache[k] = FamilyHeads().fit(X[k][tr], P[tr]).predict_proba(X[k][te])
            return cache[k]
        oof["whole"][r][te] = pred("whole")
        if FIXED in X:
            oof["fixed"][r][te] = pred(FIXED)
        oof["shared"][r][te] = pred(shared)
        for c, k in enumerate(per_fam):
            oof["family"][r][te, c] = pred(k)[:, c]
        done += 1
        print(f"  outer fold {done}/{n_outer}: shared={shared} | " + ", ".join(
            f"{GPROTEIN_CLASSES[c]}={k}" for c, k in enumerate(per_fam)), flush=True)

    res = {}
    for m in methods:
        res[m] = {}
        for c, fam in enumerate(GPROTEIN_CLASSES):
            y = P[:, c] > 0
            if y.sum() < 2 or (~y).sum() < 2:
                continue
            au = [roc_auc_score(y, o[:, c]) for o in oof[m]]
            ap_ = [average_precision_score(y, o[:, c]) / y.mean() for o in oof[m]]
            res[m][fam] = {"auroc": au, "ap_lift": ap_}
    decision, diffs = {}, {}
    for fam in res["shared"]:
        d = np.array(res["family"][fam]["auroc"]) - np.array(res["shared"][fam]["auroc"])
        diffs[fam] = {"mean": float(d.mean()), "sd": float(d.std())}
        decision[fam] = "family-specific" if d.mean() > d.std() and d.mean() > 0 else "shared"

    print(f"\nouter-fold AUROC, mean ± sd over {a.outer} outer repeats")
    print(f"{'family':<8}{'whole':>14}{'fixed combo*':>16}{'shared (nested)':>18}{'family-spec':>15}{'fam − shared':>16}  decision")
    for fam in res["shared"]:
        def cell(m):
            v = np.array(res[m][fam]["auroc"])
            return f"{v.mean():.3f}±{v.std():.3f}"
        print(f"{fam:<8}{cell('whole'):>14}{cell('fixed'):>16}{cell('shared'):>18}{cell('family'):>15}"
              f"{diffs[fam]['mean']:>+9.3f}±{diffs[fam]['sd']:.3f}  {decision[fam]}")
    print("* the regions of the fixed combination were chosen after the full-data ablation (optimistic reference)")
    print("\nshared representation chosen per outer fold:", dict(picks_shared))
    for fam, cnt in picks_family.items():
        print(f"  {fam:<8}", dict(cnt))
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "family_specific.json").write_text(json.dumps(
        {"outer_repeats": a.outer, "inner_repeats": a.inner, "rule": RULE, "results": res, "paired_diff_family_minus_shared": diffs,
         "decision": decision, "picks_shared": dict(picks_shared), "picks_family": {k: dict(v) for k, v in picks_family.items()}}, indent=2))
    print(f"\nrule: {RULE}")
    print(f"-> {OUTPUT_DIR / 'family_specific.json'}")


if __name__ == "__main__":
    main()
