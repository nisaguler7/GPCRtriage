"""
models/assay_burden.py - what a recommended assay panel recovers, against what it costs.

    python -m models.assay_burden          -> outputs/assay_burden.json
    python -m models.assay_burden --check  also assert the published operating point is reproduced

This is the analysis behind Figure 6 and it answers the reviewer's first point: a reduction in assay
burden is only a result when it is quoted beside the recovery it buys. Nothing is retrained. Every
curve is computed from the out-of-fold scores already in outputs/oof_axes.npz.

WHERE IT IS COMPUTED. On the 184 labelled receptors, out of fold. The 75 orphans have no ground
truth, so recovery cannot be measured on them; they enter only as one reported consequence - what
the chosen operating point costs in assays, read from outputs/frozen/predictions.csv.

DEFINITIONS, fixed before anything was computed.
  documented coupling   a receptor-family pair annotated primary OR secondary. This is the same
                        quantity as Table 1's `n pos` (57 / 137 / 116 / 34, 344 pairs over 184
                        receptors) and deliberately NOT the primary-class count quoted in the text
                        (38 / 105 / 72 / 11). The two have been confused once already.
  recovered             the pair's family is in the recommended panel for that receptor.
  burden                the number of families in the panel, averaged over receptors.
  receptor-level        the fraction of receptors whose panel contains at least one documented
                        coupling. One working readout is enough to run a ligand screen, so this is
                        the curve that matches the use case. It saturates early.
  coupling-level        the fraction of all 344 documented couplings recovered. This is the
                        completeness curve and it rises much more slowly. Reporting only the first
                        would be exactly the favourable framing the rest of the paper avoids.

THREE OPERATING CURVES, each a way of turning scores into a panel:
  flags       the per-family heads, sweeping the false-positive budget from 0 to 1. At each budget
              every family takes the highest-TPR threshold whose out-of-fold FPR is within it -
              the same rule models/multilabel.py applies at config.FAMILY_FLAG_MAX_FPR, so the
              budget 0.20 point on this curve IS the operating point in use.
  conformal   the conformal set, sweeping alpha. Calibrated and evaluated with the grouped protocol
              of models/conformal.coverage_check, on the same axis the reported coverage comes from,
              so the alpha = 0.1 point reproduces the published mean set size of 1.64.
  topk        the k highest families by fused score, k = 1..4. The simplest rule anyone would try.

THREE BASELINES, on the same axes, because a curve without them describes rather than argues:
  prevalence  a constant panel in order of base rate - Gi/o, then Gq/11, then Gs, then G12/13. A
              four-point staircase, and the rule a sensible experimentalist would use with no model
              at all. If the curves do not sit above this, the contribution is not demonstrated.
  nearest     the documented families of the most similar labelled receptor, with its own CV group
              excluded so a family mate cannot supply the answer. Similarity is the centred and
              scaled cosine utils/fusion.py uses, not the raw one: mean-pooled ESM vectors share a
              large common component and raw cosine is above 0.9 for almost any pair.
  random      panels of k families drawn at random, computed in closed form rather than sampled.
              This is the floor, and it is what makes the comparison about skill instead of burden:
              a method allowed 2.87 families per receptor must be compared against a baseline
              allowed 2.87.
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import FAMILY_FLAG_MAX_FPR, GPROTEIN_CLASSES, OUTPUT_DIR, CONFORMAL_ALPHA

OOF = OUTPUT_DIR / "oof_axes.npz"
OUT = OUTPUT_DIR / "assay_burden.json"
FROZEN = OUTPUT_DIR / "frozen" / "predictions.csv"


# ── recovery, the one definition every curve is scored by ─────────────────────

def recovery(panel: np.ndarray, P: np.ndarray) -> dict:
    """panel, P: (N, C) boolean. -> burden, receptor-level and coupling-level recovery."""
    doc = P > 0
    return {
        "burden": float(panel.sum(1).mean()),
        "receptor": float((panel & doc).any(1).mean()),
        "coupling": float((panel & doc).sum() / doc.sum()),
    }


# ── curve 1: the per-family flags, over the false-positive budget ─────────────

def _fpr_controlled(scores: np.ndarray, y: np.ndarray, budget: float) -> float | None:
    """The highest-TPR threshold whose out-of-fold FPR is within `budget`, or None if none keeps a
    positive. Identical to the rule in models/multilabel._family_metrics, with the budget as an
    argument instead of the constant - so this function must not be 'improved' separately."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, scores)
    ok = np.flatnonzero(fpr <= budget)
    if not len(ok):
        return None
    k = int(ok[np.argmax(tpr[ok])])
    return float(thr[k]) if np.isfinite(thr[k]) and tpr[k] > 0 else None


def flag_curve(cal: np.ndarray, P: np.ndarray, budgets: np.ndarray) -> list[dict]:
    pts = []
    for b in budgets:
        panel = np.zeros(cal.shape, dtype=bool)
        thr = {}
        for c, fam in enumerate(GPROTEIN_CLASSES):
            t = _fpr_controlled(cal[:, c], P[:, c] > 0, float(b))
            if t is not None:
                panel[:, c] = cal[:, c] >= t
                thr[fam] = t
        pts.append({"budget": float(b), "thresholds": thr,
                    "n_flagged": {fam: int(panel[:, c].sum()) for c, fam in enumerate(GPROTEIN_CLASSES)},
                    **recovery(panel, P)})
    return pts


# ── curve 2: the conformal set, over alpha ────────────────────────────────────

def conformal_curve(oof: np.ndarray, Y: np.ndarray, P: np.ndarray, groups: np.ndarray,
                    alphas: np.ndarray, n_splits: int = 5, repeats: int = 5) -> list[dict]:
    """Calibrate on whole groups, build sets on the held-out groups, average over the splits.

    Two scales are deliberately mixed and it is worth being explicit. The conformal machinery is
    calibrated against PRIMARY couplings, which is what models/conformal.py scores and what the
    reported 0.899 coverage means. Recovery is scored against documented couplings, primary or
    secondary, like every other curve here. So `coverage` below is the guarantee's own quantity and
    `receptor` is this figure's, and they are not the same number.
    """
    from models.conformal import ConformalSets
    from models.evaluation import grouped_splits
    pts = []
    for a in alphas:
        burden, rec, cov, cpl = [], [], [], []
        for _, tr, te in grouped_splits(Y, groups, n_splits, repeats):
            cs = ConformalSets(float(a)).calibrate(oof[tr], Y[tr])
            sets = cs.predict_sets(oof[te])
            r = recovery(sets, P[te])
            burden.append(r["burden"]); rec.append(r["receptor"]); cpl.append(r["coupling"])
            cov.append(float((sets & (Y[te] > 0)).any(1).mean()))
        pts.append({"alpha": float(a), "burden": float(np.mean(burden)),
                    "receptor": float(np.mean(rec)), "coupling": float(np.mean(cpl)),
                    "coverage_primary": float(np.mean(cov))})
    return pts


# ── curve 3 and the baselines ─────────────────────────────────────────────────

def topk_curve(fused: np.ndarray, P: np.ndarray) -> list[dict]:
    order = np.argsort(-fused, axis=1)
    pts = []
    for k in range(0, len(GPROTEIN_CLASSES) + 1):
        panel = np.zeros(fused.shape, dtype=bool)
        for i in range(len(fused)):
            panel[i, order[i, :k]] = True
        pts.append({"k": k, **recovery(panel, P)})
    return pts


def prevalence_curve(P: np.ndarray) -> list[dict]:
    """The constant panel, families added in order of base rate. Burden is exactly k."""
    order = np.argsort(-(P > 0).mean(0))
    pts = []
    for k in range(0, P.shape[1] + 1):
        panel = np.zeros(P.shape, dtype=bool)
        panel[:, order[:k]] = True
        pts.append({"k": k, "order": [GPROTEIN_CLASSES[c] for c in order[:k]], **recovery(panel, P)})
    return pts


def nearest_point(P: np.ndarray, groups: np.ndarray) -> dict:
    """Panel = the documented families of the nearest labelled receptor outside its own CV group."""
    z = np.load(OUTPUT_DIR / "report_bundle.npz", allow_pickle=True)
    e = z["no_embs"].astype(float)
    e = (e - e.mean(0, keepdims=True)) / (e.std(0, keepdims=True) + 1e-6)
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
    s = e @ e.T
    s[groups[:, None] == groups[None, :]] = -np.inf          # own family, and self, excluded
    nn = s.argmax(1)
    panel = (P[nn] > 0)
    return {"source": "nearest labelled receptor outside its own CV group", **recovery(panel, P)}


def random_curve(P: np.ndarray) -> list[dict]:
    """Closed form, not sampled. For a panel of k families drawn uniformly from C, a receptor with d
    documented families is missed with probability C(C-d, k)/C(C, k), and the expected fraction of
    its couplings recovered is k/C."""
    C = P.shape[1]
    d = (P > 0).sum(1)
    pts = []
    for k in range(0, C + 1):
        miss = np.array([comb(C - di, k) / comb(C, k) if C - di >= k else 0.0 for di in d])
        pts.append({"k": k, "burden": float(k), "receptor": float((1 - miss).mean()),
                    "coupling": float(k / C)})
    return pts


# ── assembly ──────────────────────────────────────────────────────────────────

def vs_prevalence(r: dict) -> dict:
    """Every curve against the prevalence staircase AT MATCHED BURDEN, which is the only comparison
    that is about skill rather than cost. The staircase is defined at integer burdens, so it is
    interpolated between them: a burden of 1.6 is reachable without a model by assaying two families
    for 60 % of receptors and one for the rest, and that mixture is the honest comparator.

    This is reported whichever way it comes out. It comes out two ways here, and both are results.
    """
    pv = r["prevalence"]
    bx = [p["burden"] for p in pv]

    def stair(b, key):
        return float(np.interp(b, bx, [p[key] for p in pv]))

    def delta(p):
        return {"burden": p["burden"],
                "receptor": p["receptor"], "receptor_prevalence": stair(p["burden"], "receptor"),
                "receptor_delta": p["receptor"] - stair(p["burden"], "receptor"),
                "coupling": p["coupling"], "coupling_prevalence": stair(p["burden"], "coupling"),
                "coupling_delta": p["coupling"] - stair(p["burden"], "coupling")}

    out = {"flags": [delta(p) | {"budget": p["budget"]} for p in r["flags"]],
           "conformal": [delta(p) | {"alpha": p["alpha"]} for p in r["conformal"]],
           "topk": [delta(p) | {"k": p["k"]} for p in r["topk"] if p["k"]],
           "nearest": delta(r["nearest"]),
           "operating_point": delta(r["operating_point"]),
           "conformal_operating_point": delta(r["conformal_operating_point"])}
    return out


def _fused(z) -> np.ndarray:
    """The fused single-label score, weighted as train.py weighted it (outputs/fusion_weights.json).
    Axes with weight 0 - tissue co-expression, here - contribute nothing, which is the point."""
    w = json.loads((OUTPUT_DIR / "fusion_weights.json").read_text(encoding="utf-8"))
    acc, tot = np.zeros(z["oof_dl"].shape), 0.0
    for a, v in w.items():
        key = f"oof_{a}"
        if v > 0 and key in z.files:
            acc += float(v) * z[key]
            tot += float(v)
    return acc / tot


def orphan_cost() -> dict | None:
    """What the operating point costs on the 75 orphans, read from the frozen file and not
    recomputed. Returns None if freeze_counts.py has not been run."""
    if not FROZEN.exists():
        return None
    import pandas as pd
    o = pd.read_csv(FROZEN)
    per = o.groupby("entry_name").flagged.sum()
    n = int(o.entry_name.nunique())
    return {"n_orphans": n, "assays": int(o.flagged.sum()), "complete_panel": 4 * n,
            "mean_families_per_receptor": float(per.mean()), "unflagged": int((per == 0).sum()),
            "reduction_pct": 100.0 * (1 - int(o.flagged.sum()) / (4 * n))}


def compute() -> dict:
    from models.multilabel import FamilyHeads
    if not OOF.exists():
        raise SystemExit(f"{OOF} not found. Run `python train.py` first.")
    z = np.load(OOF)
    P, Y, groups, raw = z["P"], z["Y"], z["groups"], z["oof_fam"]
    heads = FamilyHeads.load()
    cal = raw.copy()
    for c, iso in heads.calibrators.items():
        cal[:, c] = iso.predict(raw[:, c])

    budgets = np.unique(np.concatenate([np.linspace(0.0, 1.0, 101), [FAMILY_FLAG_MAX_FPR, 0.10]]))
    alphas = np.unique(np.concatenate([np.linspace(0.01, 0.95, 48), [CONFORMAL_ALPHA]]))

    doc = P > 0
    out = {
        "cohort": {"n_receptors": int(len(P)), "n_documented_couplings": int(doc.sum()),
                   "n_pos": {f: int(doc[:, c].sum()) for c, f in enumerate(GPROTEIN_CLASSES)},
                   "prevalence": {f: float(doc[:, c].mean()) for c, f in enumerate(GPROTEIN_CLASSES)},
                   "note": "out-of-fold on the labelled receptors; documented = primary or secondary"},
        "flags": flag_curve(cal, P, budgets),
        "conformal": conformal_curve(z["oof_ml"], Y, P, groups, alphas),
        "topk": topk_curve(_fused(z), P),
        "prevalence": prevalence_curve(P),
        "nearest": nearest_point(P, groups),
        "random": random_curve(P),
        "orphan_cost": orphan_cost(),
    }
    out["operating_point"] = next(p for p in out["flags"]
                                  if abs(p["budget"] - FAMILY_FLAG_MAX_FPR) < 1e-9)
    out["conformal_operating_point"] = next(p for p in out["conformal"]
                                            if abs(p["alpha"] - CONFORMAL_ALPHA) < 1e-9)
    out["vs_prevalence"] = vs_prevalence(out)
    return out


def check(r: dict) -> int:
    """The two points this figure shares with the published tables must land on them."""
    bad = 0
    op = r["operating_point"]
    want = {"Gs": 59, "Gi/o": 63, "Gq/11": 55, "G12/13": 38}
    if op["n_flagged"] != want:
        print(f"  FAIL flags at budget {FAMILY_FLAG_MAX_FPR}: {op['n_flagged']}, Table 1 says {want}")
        bad += 1
    cp = r["conformal_operating_point"]
    if abs(cp["burden"] - 1.64) > 0.02:
        print(f"  FAIL conformal set size at alpha {CONFORMAL_ALPHA}: {cp['burden']:.3f}, "
              "the paper says 1.64")
        bad += 1
    if abs(cp["coverage_primary"] - 0.899) > 0.005:
        print(f"  FAIL conformal coverage: {cp['coverage_primary']:.4f}, the paper says 0.899")
        bad += 1
    oc = r.get("orphan_cost")
    if oc and (oc["assays"] != 91 or oc["n_orphans"] != 75):
        print(f"  FAIL orphan cost: {oc['assays']} assays over {oc['n_orphans']} orphans, "
              "the frozen file says 91 over 75")
        bad += 1
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description="Assay burden against recovery, out of fold.")
    ap.add_argument("--check", action="store_true", help="assert the published operating points")
    args = ap.parse_args()
    r = compute()
    OUT.write_text(json.dumps(r, indent=2), encoding="utf-8")
    c, op, cp = r["cohort"], r["operating_point"], r["conformal_operating_point"]
    print(f"-> {OUT}")
    print(f"{c['n_receptors']} labelled receptors, {c['n_documented_couplings']} documented couplings "
          f"({', '.join(f'{k} {v}' for k, v in c['n_pos'].items())})")
    print()
    print("                                      burden  receptor-level  coupling-level")
    rows = [(f"flags, FPR budget {op['budget']:.2f} (in use)", op),
            (f"conformal, alpha {cp['alpha']:.2f} (in use)", cp),
            ("nearest labelled relative", r["nearest"])]
    for k in (1, 2, 3):
        rows.append((f"prevalence-ordered panel, k = {k}", r["prevalence"][k]))
        rows.append((f"random panel, k = {k}", r["random"][k]))
    for name, p in rows:
        print(f"  {name:36s} {p['burden']:5.2f}   {p['receptor']:11.3f}   {p['coupling']:12.3f}")
    print()
    print("against the prevalence staircase at matched burden (+ is above it, - is below):")
    v = r["vs_prevalence"]
    for name, p in (("flags, FPR budget 0.20 (in use)", v["operating_point"]),
                    ("conformal, alpha 0.10 (in use)", v["conformal_operating_point"]),
                    ("top-1 by fused score", v["topk"][0]),
                    ("nearest labelled relative", v["nearest"])):
        print(f"  {name:36s} receptor {p['receptor_delta']:+.3f}   coupling {p['coupling_delta']:+.3f}")
    oc = r.get("orphan_cost")
    if oc:
        print()
        print(f"on the {oc['n_orphans']} orphans the operating point costs {oc['assays']} assays "
              f"against {oc['complete_panel']} for a complete four-family panel "
              f"({oc['reduction_pct']:.1f} % fewer), {oc['unflagged']} receptors unflagged")
    if args.check:
        print()
        bad = check(r)
        if bad:
            raise SystemExit(f"{bad} published value(s) not reproduced")
        print("check: the flag and conformal operating points match the published tables")


if __name__ == "__main__":
    main()
