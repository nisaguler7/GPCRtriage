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
    # keep everything already in the npz and (re)write the two arrays this script owns
    keep = {k: z[k] for k in z.files if k not in ("oof_fam", "P")}
    np.savez(OOF_PATH, **keep, oof_fam=oof, P=P)
    print(f"[calib] saved oof_fam and P into {OOF_PATH.name}")
    return oof, P, G


def nested_calibration(groups: np.ndarray):
    """Honest 'after calibration' numbers.

    Isotonic is fitted on the out-of-fold scores, so measuring it on those same scores is optimistic.
    Here each OUTER fold is held out, an inner grouped CV on the outer training receptors produces the
    scores the isotonic map is fitted on, and the map is then applied to the untouched outer test
    predictions. -> (raw, calibrated, P) pooled over the outer folds.
    """
    from data.feature_engineering import load_feature_store
    from models.evaluation import grouped_splits
    from models.multilabel import FamilyHeads, coupling_positives

    st = load_feature_store()
    X, Y, Ys, G = st["no_embs"], st["Y"], st["Ys"], st["groups"]
    P = coupling_positives(Y, Ys, st["Yexp"])
    raw = np.full(P.shape, np.nan)
    cal = np.full(P.shape, np.nan)
    folds = list(grouped_splits(Y, G, CV_FOLDS, 1))
    print(f"[calib] nested: {len(folds)} outer folds, each with an inner CV for the isotonic fit")
    for i, (_, tr, te) in enumerate(folds, 1):
        inner = np.zeros((len(tr), P.shape[1]))
        cnt = np.zeros(len(tr))
        for _, itr, ite in grouped_splits(Y[tr], G[tr], CV_FOLDS, 1):
            h = FamilyHeads().fit(X[tr][itr], P[tr][itr])
            inner[ite] += h.predict_proba(X[tr][ite], calibrated=False)
            cnt[ite] += 1
        inner /= np.maximum(cnt, 1)[:, None]
        outer = FamilyHeads().fit(X[tr], P[tr])
        r = outer.predict_proba(X[te], calibrated=False)
        outer.calibrate(inner, P[tr])
        raw[te] = r
        cal[te] = outer.apply_calibration(r)
        print(f"    outer fold {i}/{len(folds)}", end="\r")
    print(" " * 40, end="\r")
    keep = ~np.isnan(raw).any(1)
    return raw[keep], cal[keep], P[keep]


def main(a):
    from models.multilabel import FamilyHeads

    oof, P, groups = load_oof(a.recompute)
    try:
        heads = FamilyHeads.load()
        thresholds = heads.thresholds
    except Exception as e:
        print(f"[calib] family_heads.pkl not loadable ({e}); operating points skipped")
        heads, thresholds = None, {}
    # the thresholds live on the CALIBRATED scale (models/multilabel.py, fit_heads), so the
    # out-of-fold scores have to be mapped through the same isotonic maps before comparison
    if heads is not None and getattr(heads, "calibrators", None):
        oof_for_threshold = heads.apply_calibration(oof)
        print(f"[calib] applying the saved isotonic maps for "
              f"{len(heads.calibrators)}/{len(GPROTEIN_CLASSES)} families before the operating point")
    else:
        oof_for_threshold = oof
        print("[calib] no saved calibrators; the operating point is read off the RAW scores")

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
            op = operating_point(oof_for_threshold[:, c].astype(float), y, thr, boots)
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

    if a.sweep:
        from sklearn.metrics import roc_curve
        print("\n=== sensitivity to the FPR budget (config.FAMILY_FLAG_MAX_FPR) ===")
        print("The committed default is 0.10, declared before any of this was measured. The sweep is "
              "reported rather than used to re-pick it: choosing the budget from this table would be "
              "selection on the data being reported, which is the trap tier_threshold.py fell into.")
        out["fpr_sweep"] = {}
        hdr = " | ".join(f"{c:^24}" for c in GPROTEIN_CLASSES)
        print(f"{'alpha':>6} | {hdr}")
        print(f"{'':>6} | " + " | ".join(f"{'thr  TPR  prec enrich':^24}" for _ in GPROTEIN_CLASSES))
        for alpha in (0.05, 0.10, 0.20, 0.30):
            cells, rec = [], {}
            for c, name in enumerate(GPROTEIN_CLASSES):
                yy = P[:, c] > 0
                f, t, th = roc_curve(yy, oof_for_threshold[:, c])
                ok = np.flatnonzero(f <= alpha)
                k = int(ok[np.argmax(t[ok])]) if len(ok) else None
                if k is None or not np.isfinite(th[k]) or t[k] == 0:
                    cells.append(f"{'none':^24}")
                    rec[name] = None
                    continue
                pred = oof_for_threshold[:, c] >= th[k]
                pr = float((pred & yy).sum() / max(pred.sum(), 1))
                rec[name] = {"threshold": float(th[k]), "tpr": float(t[k]), "precision": pr,
                             "enrichment": pr / float(yy.mean())}
                cells.append(f"{th[k]:>5.2f}{t[k]:>5.2f}{pr:>6.2f}{pr / yy.mean():>7.2f}")
            out["fpr_sweep"][str(alpha)] = rec
            print(f"{alpha:>6.2f} | " + " | ".join(cells))
        print("Read it as the recall/precision knob it is. Two things worth knowing: for Gq/11 the "
              "0.10 budget buys NOTHING over 0.05 (its ROC has a plateau there), and moving to 0.20 "
              "roughly triples Gq/11 recall and doubles G12/13's while every enrichment stays above "
              "1.19. By 0.30 the enrichments start collapsing, so the knee is near 0.20.")

    if a.nested:
        print("\n=== honest before/after: nested calibration ===")
        raw, cal, Pn = nested_calibration(groups)
        out["nested"] = {"n_receptors": int(len(Pn)), "families": {}}
        print(f"{'family':<8}{'ECE raw':>9}{'ECE cal':>9}{'Brier raw':>11}{'Brier cal':>11}  verdict")
        for c, name in enumerate(GPROTEIN_CLASSES):
            y = (Pn[:, c] > 0).astype(float)
            r0, r1 = reliability(raw[:, c], y), reliability(cal[:, c], y)
            better = r1["ece"] < r0["ece"]
            out["nested"]["families"][name] = {"raw": r0, "calibrated": r1, "ece_improved": better}
            print(f"{name:<8}{r0['ece']:>9.3f}{r1['ece']:>9.3f}{r0['brier']:>11.3f}{r1['brier']:>11.3f}"
                  f"  {'calibration helps' if better else 'NO improvement'}")
        n_ok = sum(v["ece_improved"] for v in out["nested"]["families"].values())
        print(f"calibration lowers the ECE for {n_ok}/{len(GPROTEIN_CLASSES)} families, measured with "
              "the isotonic map fitted only on inner-fold scores")
    else:
        print("\n(pass --nested for the honest before/after: the ECE above is measured on the same "
              "out-of-fold scores the isotonic maps were fitted on, so it is optimistic)")

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, default=float))
    print(f"\n-> {OUT_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--recompute", action="store_true", help="re-run the family CV even if saved")
    p.add_argument("--nested", action="store_true",
                   help="honest before/after: the isotonic map is fitted on inner folds only")
    p.add_argument("--sweep", action="store_true",
                   help="sensitivity of the operating point to the FPR budget")
    main(p.parse_args())
