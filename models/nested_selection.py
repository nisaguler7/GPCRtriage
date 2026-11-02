"""
models/nested_selection.py
Nested cross-validation of the representation-selection procedure (see models/region_ablation.py).

The ablation picks a representation using the same receptors it is scored on, so the score of the
selected representation is optimistic.  Here the whole procedure is repeated inside every outer training
set: candidates are scored by an inner grouped CV on the training receptors only, the pre-declared rule
picks one, and the chosen representation is evaluated on the untouched outer test receptors.

    python -m models.nested_selection                       # 3 outer repeats, 3 inner repeats
    python -m models.nested_selection --outer 5 --inner 3

Reported (all on the same outer splits)
  * nested-selected procedure           <- selection bias removed for the fixed candidate list
  * whole sequence (reference)
  * TM5in (best single region in the ablation)
  * ICL2+TM5in+TM6in fixed (its regions were chosen after the full-data ablation, so this row stays optimistic)
  * how often each representation was selected
Limitation: the candidate list itself (including the exploratory combination) was written after seeing the
full-data ablation; the nested procedure removes the bias of choosing among the candidates, not of listing them.
Independent evidence comes from the external validation on orphans, which is never used for tuning.
Output: outputs/nested_selection.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_DIR, CV_FOLDS, GPROTEIN_CLASSES, RANDOM_SEED

REFERENCES = ["whole", "TM5in", "ICL2+TM5in+TM6in"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", type=int, default=3, help="outer CV repeats")
    ap.add_argument("--inner", type=int, default=3, help="inner CV repeats used for the selection")
    a = ap.parse_args()

    import os
    from sklearn.metrics import roc_auc_score
    from data.feature_engineering import load_feature_store, region_vectors
    from models.evaluation import cross_validate, baseline_logreg, grouped_splits, metrics
    from models.multilabel import coupling_positives, FamilyHeads
    from models.region_ablation import build_candidates, select, CONTROL, EXPLORATORY, RULE
    # Set, not popped: this script picks a representation per outer fold, so it must start from the
    # unmodified store regardless of what the default representation is.
    os.environ["AGENTGPCR_REPR"] = "whole"
    st = load_feature_store()
    reg = region_vectors()
    if not reg:
        raise SystemExit("No region vectors in the feature store (see models.region_ablation).")
    li, Y, Ys, G = st["label_idx"], st["Y"], st["Ys"], st["groups"]
    P = coupling_positives(Y, Ys, st["Yexp"])
    X = {k: v[li] for k, v in build_candidates(st, reg).items()}
    selectable = [k for k in X if k != CONTROL]
    refs = [r for r in REFERENCES if r in X]
    N, C = Y.shape

    names = ["nested"] + refs
    oof_sl = {n: [np.zeros((N, C)) for _ in range(a.outer)] for n in names}
    oof_ml = {n: [np.zeros((N, C)) for _ in range(a.outer)] for n in names}
    chosen = Counter()
    n_outer = a.outer * CV_FOLDS
    print(f"[nested] {len(selectable)} selectable candidates | outer {a.outer} x {CV_FOLDS} folds | "
          f"inner {a.inner} repeats", flush=True)
    done = 0
    for r, tr, te in grouped_splits(Y, G, CV_FOLDS, a.outer, seed=RANDOM_SEED + 1000):
        rows = {}
        for k in selectable:
            cv = cross_validate(baseline_logreg(X[k][tr], Y[tr]), Y[tr], G[tr], Ys[tr], CV_FOLDS, a.inner)["metrics"]
            rows[k] = {"macro_f1_mean": cv.get("macro_f1_repeat_mean") or 0.0,
                       "macro_f1_sd": cv.get("macro_f1_repeat_sd") or 0.0}
        sel, _ = select(rows)
        chosen[sel] += 1
        for n in names:
            k = sel if n == "nested" else n
            oof_sl[n][r][te] = baseline_logreg(X[k], Y)(tr, te)
            oof_ml[n][r][te] = FamilyHeads().fit(X[k][tr], P[tr]).predict_proba(X[k][te])
        done += 1
        print(f"  outer fold {done}/{n_outer}: selected {sel}", flush=True)

    def summarise(n):
        f1s = [metrics(o, Y).get("macro_f1", np.nan) for o in oof_sl[n]]
        t1s = [metrics(o, Y)["top1_hit"] for o in oof_sl[n]]
        auc = {}
        for c, fam in enumerate(GPROTEIN_CLASSES):
            y = P[:, c] > 0
            if y.sum() >= 2 and (~y).sum() >= 2:
                auc[fam] = float(np.mean([roc_auc_score(y, o[:, c]) for o in oof_ml[n]]))
        return {"macro_f1_mean": float(np.mean(f1s)), "macro_f1_sd": float(np.std(f1s)), "macro_f1_by_repeat": f1s,
                "top1_mean": float(np.mean(t1s)), "top1_sd": float(np.std(t1s)), "auroc": auc}

    res = {n: summarise(n) for n in names}
    for n in names:
        if n == "nested":
            continue
        d = np.array(res["nested"]["macro_f1_by_repeat"]) - np.array(res[n]["macro_f1_by_repeat"])
        res[n]["nested_minus_this"] = {"mean": float(d.mean()), "sd": float(d.std())}

    print(f"\n{'procedure':<28}{'macroF1':>9}{'±sd':>7}{'top1':>7}" + "".join(f"{'AUC ' + c:>13}" for c in GPROTEIN_CLASSES))
    for n in names:
        r_ = res[n]
        label = "nested selection" if n == "nested" else n + (" (fixed)" if n == EXPLORATORY else "")
        print(f"{label:<28}{r_['macro_f1_mean']:>9.3f}{r_['macro_f1_sd']:>7.3f}{r_['top1_mean']:>7.3f}"
              + "".join(f"{r_['auroc'].get(c, float('nan')):>13.3f}" for c in GPROTEIN_CLASSES))
    print("\nnested macro-F1 minus reference (mean ± sd over outer repeats)")
    for n in refs:
        d = res[n]["nested_minus_this"]
        print(f"  vs {n:<22}{d['mean']:+.3f} ± {d['sd']:.3f}")
    print("\nselected representation per outer fold:")
    for k, v in chosen.most_common():
        print(f"  {k:<22}{v}/{n_outer}")
    OUTPUT_DIR.mkdir(exist_ok=True)
    out = {"outer_repeats": a.outer, "inner_repeats": a.inner, "rule": RULE,
           "selected_counts": dict(chosen), "results": res}
    (OUTPUT_DIR / "nested_selection.json").write_text(json.dumps(out, indent=2))
    print(f"-> {OUTPUT_DIR / 'nested_selection.json'}")


if __name__ == "__main__":
    main()
