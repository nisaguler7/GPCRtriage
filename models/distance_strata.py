"""
models/distance_strata.py - what distance from the labelled set costs the PER-FAMILY output.

    python -m models.distance_strata        -> outputs/distance_strata.json

Major 5's second half. The published Figure 4 shows top-1 accuracy for one axis falling from 0.793
to 0.565 while macro-F1 does not fall monotonically, and the paper's headline output is four
calibrated family heads. Neither panel says anything about them, so as it stood the claim that
performance degrades with distance from the labelled set was supported for a quantity the paper
explicitly declines to lead with. Nothing is retrained here: the out-of-fold family scores, the
fold assignments and the similarities are already on disk.

FOUR DESIGN DECISIONS, settled before anything was computed, so that this does not become the
fourteenth hypothesis that looked significant once.

  distance   unchanged: the highest centred cosine to the labelled receptors of the fold that held
             the receptor out. The new panels then sit beside the old ones without a second
             explanation.
  strata     unchanged: near half, far half, hardest quartile. They are quantiles and they OVERLAP
             by design - the hardest quartile is a subset of the far half - so the counts do not
             sum to 184, and the caption has to keep saying so.
  reporting  per-family AUROC and average precision per stratum, each with the positive and
             negative count for that family in that stratum. Where a stratum holds fewer than
             MIN_POS of either class the entry is `not estimable` rather than a point that will be
             read as a trend. G12/13 has 34 positives in all, so the hardest quartile holds about
             eight.
  intervals  family-grouped bootstrap WITHIN each stratum, and a permutation null computed WITHIN
             the stratum. A global null would absorb the very effect being tested.

TWO ADDITIONS that make this an analysis rather than a repair.

  coverage   empirical conformal coverage per stratum. The guarantee is marginal over the
             calibration distribution, and the reviewer's point under Major 4 is that deployed
             orphans may sit further from labelled relatives than calibration receptors do. If
             coverage holds in the far half the guarantee travels; if it drops, we have found and
             reported the exact condition under which our own guarantee weakens.
  deployed   where the 75 orphans actually fall on this axis. This converts an abstract caveat
             into a number: if most orphans sit in the near half the degradation is real but
             largely hypothetical for this cohort, and if most sit beyond the labelled range that
             belongs in the Abstract. One asymmetry is worth stating rather than hiding - a
             labelled receptor's similarity excludes its own fold, while an orphan's is taken over
             all 184 labelled receptors, because that is what deployment actually does.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CONFORMAL_ALPHA, GPROTEIN_CLASSES, OUTPUT_DIR

OUT = OUTPUT_DIR / "distance_strata.json"
MIN_POS = 5          # below this, in either class, a stratum is reported as not estimable
N_BOOT = 2000
N_PERM = 500
SEED = 0
STRATA = ("near_half", "far_half", "hardest_quartile")


def masks(nn: np.ndarray) -> dict[str, np.ndarray]:
    med, q1 = float(np.median(nn)), float(np.quantile(nn, 0.25))
    return {"near_half": nn >= med, "far_half": nn < med, "hardest_quartile": nn <= q1}


def _auroc_ap(score, y):
    from sklearn.metrics import average_precision_score, roc_auc_score
    return float(roc_auc_score(y, score)), float(average_precision_score(y, score))


def family_by_stratum(raw, P, groups, nn, n_boot, n_perm, seed) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for name, m in masks(nn).items():
        idx = np.flatnonzero(m)
        g = groups[idx]
        uniq = np.unique(g)
        by_group = {u: idx[g == u] for u in uniq}
        fams = {}
        for c, fam in enumerate(GPROTEIN_CLASSES):
            y = (P[idx, c] > 0).astype(int)
            npos, nneg = int(y.sum()), int((1 - y).sum())
            if npos < MIN_POS or nneg < MIN_POS:
                fams[fam] = {"n_pos": npos, "n_neg": nneg, "estimable": False,
                             "reason": f"fewer than {MIN_POS} of one class in this stratum"}
                continue
            s = raw[idx, c]
            auroc, ap = _auroc_ap(s, y)
            a_draws, p_draws = [], []
            for _ in range(n_boot):
                pick = rng.choice(uniq, size=len(uniq), replace=True)
                ridx = np.concatenate([by_group[u] for u in pick])
                yy = (P[ridx, c] > 0).astype(int)
                if yy.sum() < 2 or (1 - yy).sum() < 2:
                    continue
                a_, p_ = _auroc_ap(raw[ridx, c], yy)
                a_draws.append(a_)
                p_draws.append(p_)
            # the null is computed INSIDE the stratum: a global one would absorb the effect
            null = [_auroc_ap(s, rng.permutation(y))[0] for _ in range(n_perm)]
            fams[fam] = {
                "n_pos": npos, "n_neg": nneg, "estimable": True,
                "auroc": auroc, "auroc_ci95": [float(np.percentile(a_draws, 2.5)),
                                               float(np.percentile(a_draws, 97.5))],
                "ap": ap, "ap_ci95": [float(np.percentile(p_draws, 2.5)),
                                      float(np.percentile(p_draws, 97.5))],
                "auroc_null95": float(np.percentile(null, 95)),
                "above_null": bool(auroc > np.percentile(null, 95)),
            }
        out[name] = {"n": int(m.sum()), "nn_sim_mean": float(nn[m].mean()),
                     "nn_sim_range": [float(nn[m].min()), float(nn[m].max())], "families": fams}
    return out


def coverage_by_stratum(oof_ml, Y, groups, nn, alpha=CONFORMAL_ALPHA,
                        n_splits=5, repeats=5, seed=0) -> dict:
    """Same grouped protocol as the reported coverage; the hits are then split by stratum."""
    from models.conformal import ConformalSets
    from models.evaluation import grouped_splits
    m = masks(nn)
    hits = {k: [] for k in STRATA}
    sizes = {k: [] for k in STRATA}
    for _, tr, te in grouped_splits(Y, groups, n_splits, repeats, seed):
        cs = ConformalSets(alpha).calibrate(oof_ml[tr], Y[tr])
        sets = cs.predict_sets(oof_ml[te])
        hit = (sets & (Y[te] > 0)).any(1)
        size = sets.sum(1)
        for k in STRATA:
            sel = m[k][te]
            if sel.any():
                hits[k].append(float(hit[sel].mean()))
                sizes[k].append(float(size[sel].mean()))
    return {k: {"coverage": float(np.mean(hits[k])), "mean_set_size": float(np.mean(sizes[k])),
                "n": int(m[k].sum()), "target": 1 - alpha} for k in STRATA}


def deployed(nn_labelled: np.ndarray) -> dict:
    """Where the 75 orphans sit on the same axis, read from the prediction record."""
    p = OUTPUT_DIR / "orphan_predictions.csv"
    if not p.exists():
        return {}
    sims = [float(r["nearest_sim"]) for r in csv.DictReader(p.open(encoding="utf-8"))
            if r["status"] == "predicted" and r["nearest_sim"]]
    sims = np.array(sims)
    med, q1 = float(np.median(nn_labelled)), float(np.quantile(nn_labelled, 0.25))
    return {
        "n": int(len(sims)),
        "orphan_sims": [round(float(s), 4) for s in sorted(sims)],
        "labelled_sims": [round(float(s), 4) for s in sorted(nn_labelled)],
        "median_orphan": float(np.median(sims)), "median_labelled": med,
        "in_near_half": int((sims >= med).sum()),
        "in_far_half": int((sims < med).sum()),
        "in_hardest_quartile": int((sims <= q1).sum()),
        "below_labelled_range": int((sims < nn_labelled.min()).sum()),
        "note": "a labelled receptor's similarity excludes its own fold; an orphan's is taken over "
                "all 184 labelled receptors, which is what deployment does",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Per-family performance against distance from the labelled set.")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    a = ap.parse_args()

    z = np.load(OUTPUT_DIR / "oof_axes.npz")
    P, Y, groups, raw, nn = z["P"], z["Y"], z["groups"], z["oof_fam"], z["nn_sim"]
    print(f"[strata] {len(P)} labelled receptors, {len(np.unique(groups))} groups, "
          f"{a.n_boot} grouped resamples and {a.n_perm} permutations per family and stratum")

    res = {
        "rule": "Receptors are stratified by the highest centred cosine to the labelled receptors "
                "of the fold that held them out. The cuts are quantiles of that similarity and the "
                "strata OVERLAP: the hardest quartile is a subset of the far half, so the counts "
                "do not sum to the cohort.",
        "min_class_for_estimate": MIN_POS,
        "resampling_unit": "cross-validation group, within the stratum",
        "null_unit": "the family's own binary label vector permuted within the stratum",
        "per_family": family_by_stratum(raw, P, groups, nn, a.n_boot, a.n_perm, SEED),
        "conformal": coverage_by_stratum(z["oof_ml"], Y, groups, nn),
        "deployed": deployed(nn),
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"-> {OUT}")

    print()
    print(f"{'family':8s}" + "".join(f"{s.replace('_', ' '):>28}" for s in STRATA))
    for c, fam in enumerate(GPROTEIN_CLASSES):
        row = f"{fam:8s}"
        for s in STRATA:
            d = res["per_family"][s]["families"][fam]
            if not d["estimable"]:
                cell = "not estimable ({}+)".format(d["n_pos"])
            else:
                lo, hi = d["auroc_ci95"]
                cell = "{:.3f} [{:.2f}, {:.2f}] {}+".format(d["auroc"], lo, hi, d["n_pos"])
            row += "{:>28}".format(cell)
        print(row)
    print()
    print("conformal coverage by stratum (target 0.90)")
    for s in STRATA:
        d = res["conformal"][s]
        print(f"  {s.replace('_', ' '):18s} {d['coverage']:.3f}   mean set size {d['mean_set_size']:.2f}   n = {d['n']}")
    dp = res["deployed"]
    if dp:
        print()
        print(f"the 75 orphans on the same axis: median {dp['median_orphan']:.3f} against "
              f"{dp['median_labelled']:.3f} for the labelled set")
        print(f"  near half {dp['in_near_half']}, far half {dp['in_far_half']}, "
              f"hardest quartile {dp['in_hardest_quartile']}, "
              f"below the labelled range {dp['below_labelled_range']}")


if __name__ == "__main__":
    main()
