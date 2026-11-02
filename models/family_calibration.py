"""
models/family_calibration.py
A calibrated statement for the PRIMARY output - the per-family heads.

    python -m models.family_calibration              # uses outputs/oof_axes.npz
    python -m models.family_calibration --recompute  # re-runs the family CV first (<1 min)

Why this exists
  The reporting hierarchy makes the per-family (multi-label) output primary, but the only calibrated
  thing in the project was the conformal set - and that is calibrated from ONE axis's single-label
  softmax score (models/ml_model.py: ConformalSets().calibrate(cv["oof"], Y) on the XGBoost axis).
  Its guarantee is per RECEPTOR: "the set contains a true primary coupling about 90 % of the time".
  That is not a statement about any individual family, so the primary output had none of its own.

What is reported, per family
  * reliability: the observed positive rate inside each predicted-probability bin, with the
    Expected Calibration Error and the Brier score. This answers the plain question - when a head
    says 0.8, does roughly 80 % of that group actually couple?
  * the operating point the pipeline ACTUALLY uses (the Youden threshold stored in
    models/checkpoints/family_heads.pkl), with its out-of-fold TPR and FPR and family-level
    bootstrap intervals.

Deliberately NOT done here: no new threshold is selected and nothing is refitted. Choosing an
operating point on the same out-of-fold scores it is then scored on is how models/tier_threshold.py
produced a "significant" cut that did not survive the next retraining. The numbers below describe
the scores as they are; the only threshold shown is the one already in use.

Caveat that belongs in any write-up: 184 receptors over 5 bins is thin, so the reliability table is
indicative and the bootstrap intervals are wide. Report the intervals.

Output: outputs/family_calibration.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_DIR, GPROTEIN_CLASSES, CV_FOLDS, CV_REPEATS, RANDOM_SEED

OOF_PATH = OUTPUT_DIR / "oof_axes.npz"
OUT_PATH = OUTPUT_DIR / "family_calibration.json"
N_BINS = 5
N_BOOT = 2000


def reliability(p: np.ndarray, y: np.ndarray, n_bins: int = N_BINS) -> dict:
    """Observed positive rate per predicted-probability bin, plus ECE and Brier."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        n = int(m.sum())
        if not n:
            bins.append({"range": [round(lo, 2), round(hi, 2)], "n": 0})
            continue
        conf, obs = float(p[m].mean()), float(y[m].mean())
        ece += (n / len(p)) * abs(obs - conf)
        bins.append({"range": [round(lo, 2), round(hi, 2)], "n": n,
                     "mean_predicted": round(conf, 4), "observed_rate": round(obs, 4)})
    return {"bins": bins, "ece": float(ece), "brier": float(np.mean((p - y) ** 2)),
            "base_rate": float(y.mean())}


def _boot_groups(groups: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ug}
    return [np.concatenate([members[g] for g in rng.choice(ug, size=len(ug), replace=True)])
            for _ in range(n_boot)]


def operating_point(p: np.ndarray, y: np.ndarray, thr: float, boots) -> dict:
    """TPR and FPR at the threshold already in use, with a family-level bootstrap interval."""
    def rates(pp, yy):
        flag = pp >= thr
        tpr = float((flag & (yy > 0)).sum() / max((yy > 0).sum(), 1))
        fpr = float((flag & (yy == 0)).sum() / max((yy == 0).sum(), 1))
        return tpr, fpr

    tpr, fpr = rates(p, y)
    bt, bf = [], []
    for ix in boots:
        if (y[ix] > 0).any() and (y[ix] == 0).any():
            a, b = rates(p[ix], y[ix])
            bt.append(a)
            bf.append(b)
    def q(v):
        return ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v
                else [float("nan"), float("nan")])

    flag = p >= thr
    n_flag = int(flag.sum())
    return {"threshold": float(thr), "tpr": tpr, "fpr": fpr,
            "tpr_ci95": q(bt), "fpr_ci95": q(bf),
            "precision": float(((flag) & (y > 0)).sum() / max(n_flag, 1)),
            "n_flagged": n_flag}


def load_oof(recompute: bool):
    """-> (oof_fam, P, groups). Recomputes the family CV when the npz predates oof_fam."""
    z = np.load(OOF_PATH) if OOF_PATH.exists() else None
    if z is not None and "oof_fam" in z.files and not recompute:
        return z["oof_fam"], z["P"], z["groups"]
    if z is None:
        raise SystemExit(f"{OOF_PATH} not found. Run train.py first.")
    print("[calib] oof_fam not in the npz (or --recompute): re-running the family CV, under a minute")
    from data.feature_engineering import load_feature_store
    from models.multilabel import coupling_positives, multilabel_cv
    st = load_feature_store()
    X, Y, Ys, G = st["no_embs"], st["Y"], st["Ys"], st["groups"]
    if len(Y) != len(z["Y"]):
        raise SystemExit(f"feature store has {len(Y)} labelled receptors, {OOF_PATH.name} has "
                         f"{len(z['Y'])}; re-run train.py so the two agree")
    P = coupling_positives(Y, Ys, st["Yexp"])
    oof = multilabel_cv(X, P, Y, G, CV_FOLDS, CV_REPEATS)["oof"]
    # keep everything already in the npz and add the two new arrays
    np.savez(OOF_PATH, **{k: z[k] for k in z.files}, oof_fam=oof, P=P)
    print(f"[calib] saved oof_fam and P into {OOF_PATH.name}")
    return oof, P, G


def main(a):
    from models.multilabel import FamilyHeads

    oof, P, groups = load_oof(a.recompute)
    try:
        thresholds = FamilyHeads.load().thresholds
    except Exception as e:
        print(f"[calib] family_heads.pkl not loadable ({e}); operating points skipped")
        thresholds = {}

    boots = _boot_groups(groups, N_BOOT, RANDOM_SEED)
    out = {"n_receptors": int(len(P)), "n_bins": N_BINS, "n_boot": N_BOOT,
           "note": ("Reliability and the operating point ALREADY in use. No threshold is selected "
                    "here and nothing is refitted, so these numbers carry no selection optimism. "
                    "184 receptors over 5 bins is thin: quote the intervals."),
           "families": {}}

    print(f"[calib] {len(P)} receptors, {N_BINS} bins, {N_BOOT} family-level bootstrap resamples")
    print(f"{'family':<8}{'base':>7}{'ECE':>8}{'Brier':>8}{'thr':>7}{'TPR':>7}"
          f"{'[95% CI]':>18}{'FPR':>7}{'[95% CI]':>18}{'prec':>7}")
    for c, name in enumerate(GPROTEIN_CLASSES):
        y = (P[:, c] > 0).astype(float)
        p = oof[:, c].astype(float)
        rel = reliability(p, y)
        rec = {"reliability": rel}
        line = (f"{name:<8}{rel['base_rate']:>7.2f}{rel['ece']:>8.3f}{rel['brier']:>8.3f}")
        thr = thresholds.get(c, thresholds.get(str(c)))
        if thr is not None:
            op = operating_point(p, y, thr, boots)
            rec["operating_point"] = op
            tci = "[{:.2f}, {:.2f}]".format(*op["tpr_ci95"])
            fci = "[{:.2f}, {:.2f}]".format(*op["fpr_ci95"])
            line += (f"{op['threshold']:>7.2f}{op['tpr']:>7.2f}{tci:>18}"
                     f"{op['fpr']:>7.2f}{fci:>18}{op['precision']:>7.2f}")
        else:
            rec["operating_point"] = None
            line += f"{'not flagged by the CV rule':>57}"
        out["families"][name] = rec
        print(line)

    print("\nreliability (observed positive rate per predicted-probability bin)")
    for name, rec in out["families"].items():
        cells = []
        for b in rec["reliability"]["bins"]:
            if b["n"]:
                cells.append(f"{b['range'][0]:.1f}-{b['range'][1]:.1f}: "
                             f"{b['observed_rate']:.2f} (n={b['n']})")
        print(f"  {name:<8}" + "   ".join(cells))

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, default=float))
    print(f"\n-> {OUT_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--recompute", action="store_true", help="re-run the family CV even if saved")
    main(p.parse_args())
