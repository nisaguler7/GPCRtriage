"""
models/tier_calibration.py
Does the confidence the pipeline reports match how often it is right?  Uses the out-of-fold (family-grouped
cross-validation) probabilities of every supervised axis that train.py saves to outputs/oof_axes.npz, fuses
them exactly as for orphans (same weights) and measures the hit rate by

  * agreement level: all 4 supervised axes vote for the fused class | 3 of 4 | at most 2
    (this is the vote part of the tier rule; the conformal-set and nearest-neighbour conditions of tier 1 need
     per-receptor out-of-fold conformal sets and neighbour similarities and are therefore not reproduced here)
  * fused-confidence tertiles, with mean confidence vs observed hit rate and the expected calibration error

    python -m models.tier_calibration

Hit = fused top class is a primary GtoPdb coupling of the receptor; lenient = primary or secondary.
Output: outputs/tier_calibration.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_DIR

SUP = ("dl", "lr", "maml", "ml")


def _wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(float(c - h), 3), round(float(c + h), 3)]


def calibrate(oof: dict, Y: np.ndarray, Ys: np.ndarray, weights: dict) -> dict:
    axes = [a for a in oof if a in weights]
    fused = sum(weights[a] * oof[a] for a in axes)
    fused = fused / fused.sum(1, keepdims=True)
    top, conf = fused.argmax(1), fused.max(1)
    sup = [a for a in axes if a in SUP]
    n_sup = np.sum([oof[a].argmax(1) == top for a in sup], axis=0)
    hit = Y[np.arange(len(Y)), top] > 0
    hit_len = (Y + Ys)[np.arange(len(Y)), top] > 0
    n_all = len(sup)

    def block(mask):
        n = int(mask.sum())
        return {"n": n, "hit": float(hit[mask].mean()) if n else None, "hit_ci95": _wilson(int(hit[mask].sum()), n),
                "lenient_hit": float(hit_len[mask].mean()) if n else None,
                "mean_confidence": float(conf[mask].mean()) if n else None}
    out = {"overall": block(np.ones(len(Y), bool)), "n_supervised_axes": n_all, "by_agreement": {}, "by_confidence": {}}
    out["by_agreement"][f"all {n_all} agree"] = block(n_sup == n_all)
    out["by_agreement"][f"{n_all - 1} of {n_all} agree"] = block(n_sup == n_all - 1)
    out["by_agreement"][f"<= {n_all - 2} agree"] = block(n_sup <= n_all - 2)
    edges = np.quantile(conf, [0, 1 / 3, 2 / 3, 1])
    ece = 0.0
    for i, name in enumerate(("low", "middle", "high")):
        m = (conf >= edges[i]) & ((conf <= edges[i + 1]) if i == 2 else (conf < edges[i + 1]))
        b = block(m)
        b["confidence_range"] = [round(float(edges[i]), 3), round(float(edges[i + 1]), 3)]
        out["by_confidence"][name] = b
        if b["n"]:
            ece += b["n"] / len(Y) * abs(b["hit"] - b["mean_confidence"])
    out["ece_tertiles"] = float(ece)
    return out


def main():
    from utils.fusion import load_weights
    p = OUTPUT_DIR / "oof_axes.npz"
    if not p.exists():
        raise SystemExit(f"{p} not found. It is written by train.py; run the full training once.")
    z = np.load(p)
    oof = {k[4:]: z[k] for k in z.files if k.startswith("oof_")}
    weights, from_cv = load_weights(list(oof))
    res = calibrate(oof, z["Y"], z["Ys"], weights)
    res["weights"] = weights
    (OUTPUT_DIR / "tier_calibration.json").write_text(json.dumps(res, indent=2))
    o = res["overall"]
    print(f"out-of-fold fused prediction on {o['n']} labelled receptors: hit {o['hit']:.3f} CI95 {o['hit_ci95']} "
          f"(lenient {o['lenient_hit']:.3f}); mean reported confidence {o['mean_confidence']:.3f}")
    print(f"\n{'agreement of supervised axes':<30}{'n':>5}{'hit':>8}{'CI95':>18}{'lenient':>9}{'mean conf':>11}")
    for k, v in res["by_agreement"].items():
        if v["n"]:
            print(f"{k:<30}{v['n']:>5}{v['hit']:>8.3f}{str(v['hit_ci95']):>18}{v['lenient_hit']:>9.3f}{v['mean_confidence']:>11.3f}")
    print(f"\n{'confidence tertile':<30}{'n':>5}{'hit':>8}{'CI95':>18}{'mean conf':>11}  range")
    for k, v in res["by_confidence"].items():
        if v["n"]:
            print(f"{k:<30}{v['n']:>5}{v['hit']:>8.3f}{str(v['hit_ci95']):>18}{v['mean_confidence']:>11.3f}  {v['confidence_range']}")
    print(f"expected calibration error (tertiles): {res['ece_tertiles']:.3f}")
    print("note: tier-1 conformal/neighbour conditions are not reproduced here (see module docstring)")
    print(f"-> {OUTPUT_DIR / 'tier_calibration.json'}")


if __name__ == "__main__":
    main()
