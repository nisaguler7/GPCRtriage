"""
models/homology_strata_report.py
Re-cut the homology strata from the out-of-fold predictions train.py already saved, without retraining.

    python -m models.homology_strata_report            # print and update outputs/cv_summary.json
    python -m models.homology_strata_report --print    # print only, write nothing

train.py stores every axis's out-of-fold probabilities AND the nearest-out-of-fold-relative similarity
(outputs/oof_axes.npz, written with nn_sim for exactly this reason). The strata are a way of SLICING
those predictions, not of producing them, so changing the cuts needs no model fitting: a 40-minute
run is not required to answer "what if the cut were elsewhere".

Keeping cv_summary.json in step matters: the file is what the paper quotes, and a stale
homology_strata block written under an older cut would silently disagree with models/evaluation.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_DIR

OOF_PATH = OUTPUT_DIR / "oof_axes.npz"
SUMMARY_PATH = OUTPUT_DIR / "cv_summary.json"


def main(a):
    from models.evaluation import homology_stratified, format_strata

    if not OOF_PATH.exists():
        raise SystemExit(f"{OOF_PATH} not found. Run train.py first.")
    z = np.load(OOF_PATH)
    if "nn_sim" not in z:
        raise SystemExit(f"{OOF_PATH.name} predates the homology strata (no 'nn_sim' array). "
                         "Re-run train.py once to record it.")
    Y, Ys, nn = z["Y"], z["Ys"], z["nn_sim"]
    axes = sorted(k[4:] for k in z.files if k.startswith("oof_"))
    print(f"[strata] {len(Y)} labelled receptors, axes: {', '.join(axes)}")

    strata = {}
    for ax in axes:
        strata[ax] = homology_stratified(z[f"oof_{ax}"], Y, nn, Ys, n_perm=a.perm)
        print(f"\n--- {ax} ---\n" + format_strata(strata[ax]))

    if a.print_only:
        print("\n(--print: cv_summary.json left unchanged)")
        return
    if not SUMMARY_PATH.exists():
        raise SystemExit(f"{SUMMARY_PATH} not found; nothing to update (use --print).")
    summary = json.loads(SUMMARY_PATH.read_text())
    summary["homology_strata"] = strata
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\n-> updated homology_strata in {SUMMARY_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--print", dest="print_only", action="store_true", help="do not write cv_summary.json")
    p.add_argument("--perm", type=int, default=200, help="permutation-null draws per stratum")
    main(p.parse_args())
