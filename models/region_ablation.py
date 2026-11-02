"""
models/region_ablation.py
Which part of the receptor carries the G protein-coupling signal?  The same family-grouped, repeated
cross-validation is run on ESM-2 vectors pooled over different regions (see data/regions.py):

    python -m models.region_ablation                  # 10 CV repeats (default)
    python -m models.region_ablation --repeats 5 --boot 300

Candidates
  main set (declared before the analysis):
      whole | ICL1 | ICL2 | ICL3 | TM3in | TM5in | TM6in | H8C | IC_union | CONTACT |
      ACTIVATION_CORE | whole+IC_union
      (CONTACT = receptor positions contacting the G protein in experimental structures, from published data;
       ACTIVATION_CORE = the ten class A nodes that persist across OFF -> ON, Gentile et al. 2026. The two
       come from different structural analyses and are NOT the same question: touching the G protein vs.
       being required for activation. Both are in the main set so neither is selected after the fact.)
  negative control (never selectable):  EC_union
  exploratory combination (declared as exploratory):  ICL2+TM5in+TM6in

Reported per candidate
  * macro-F1 and top-1 hit: mean and SD over the CV repeats (identical splits for all candidates)
  * 95 % interval of the macro-F1 from a family-level bootstrap (whole families are resampled)
  * paired difference to the whole-sequence vector with its bootstrap interval
  * multi-label AUROC per G protein family and the number of families above the permutation null

Selection rule (fixed in advance):
  1. best = main-set candidate with the highest repeat-mean macro-F1.
  2. The exploratory combination replaces `best` only if its repeat-mean macro-F1 exceeds that of `best`
     by more than one repeat-SD of `best`; otherwise the simpler representation is kept.
Output: outputs/region_ablation.json.  Train with
    $env:AGENTGPCR_REPR='<selected>'
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_DIR, CV_FOLDS, GPROTEIN_CLASSES, RANDOM_SEED

MAIN_REGIONS = ["ICL1", "ICL2", "ICL3", "TM3in", "TM5in", "TM6in", "H8C", "IC_union", "CONTACT",
                "ACTIVATION_CORE"]
CONTROL = "EC_union"
EXPLORATORY = "ICL2+TM5in+TM6in"
RULE = ("best = highest repeat-mean macro-F1 in the main set (control excluded); the exploratory combination "
        "is selected only if its repeat-mean macro-F1 exceeds best by more than one repeat-SD of best")


def _boot_indices(groups: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    """Family-level bootstrap: resample whole groups with replacement."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ug}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        out.append(np.concatenate([members[g] for g in pick]))
    return out


def _macro_f1(oof, Y, idx):
    from models.evaluation import metrics
    return metrics(oof[idx], Y[idx]).get("macro_f1", np.nan)


def select(rows: dict) -> tuple[str, str]:
    """Apply the pre-declared selection rule to the per-candidate summary. -> (selected, reason)"""
    main = [k for k in rows if k not in (CONTROL, EXPLORATORY)]
    best = max(main, key=lambda k: rows[k]["macro_f1_mean"])
    if EXPLORATORY in rows:
        gain = rows[EXPLORATORY]["macro_f1_mean"] - rows[best]["macro_f1_mean"]
        if gain > rows[best]["macro_f1_sd"]:
            return EXPLORATORY, (f"exploratory combination exceeds {best} by {gain:.3f} "
                                 f"(> 1 repeat-SD = {rows[best]['macro_f1_sd']:.3f})")
        return best, (f"exploratory combination does not exceed {best} by more than one repeat-SD "
                      f"(gain {gain:+.3f}, SD {rows[best]['macro_f1_sd']:.3f}); simpler representation kept")
    return best, "highest repeat-mean macro-F1 in the main set"


def build_candidates(st: dict, reg: dict) -> dict:
    """{name: (N, D) matrix} for the main set, the negative control and the exploratory combination."""
    cands = {"whole": st["emb_whole"]}
    cands.update({k: reg[k] for k in MAIN_REGIONS if k in reg})
    cands["whole+IC_union"] = np.concatenate([st["emb_whole"], reg["IC_union"]], axis=1)
    if CONTROL in reg:
        cands[CONTROL] = reg[CONTROL]
    parts = EXPLORATORY.split("+")
    if all(p in reg for p in parts):
        cands[EXPLORATORY] = np.concatenate([reg[p] for p in parts], axis=1)
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()

    import os
    from data.feature_engineering import load_feature_store, region_vectors
    from models.evaluation import cross_validate, baseline_logreg
    from models.multilabel import coupling_positives, multilabel_cv
    # This script compares representations itself, so it must load the store unmodified. Set the
    # variable rather than popping it: the whole sequence is a candidate here, and relying on the
    # absence of the variable would make the run depend on what the default happens to be.
    os.environ["AGENTGPCR_REPR"] = "whole"
    st = load_feature_store()
    reg = region_vectors()
    if not reg:
        raise SystemExit("No region vectors in the feature store. Run data.fetch_gpcrdb_residues, then "
                         "`python -m data.feature_engineering --force`.")
    li, Y, Ys, G = st["label_idx"], st["Y"], st["Ys"], st["groups"]
    P = coupling_positives(Y, Ys, st["Yexp"])

    cands = build_candidates(st, reg)

    boots = _boot_indices(G, a.boot, RANDOM_SEED)
    rows, oofs, bootf1 = {}, {}, {}
    print(f"[ablation] {len(cands)} candidates, {a.repeats} CV repeats x {CV_FOLDS} folds, "
          f"{a.boot} family-level bootstrap resamples", flush=True)
    print(f"{'representation':<20}{'dim':>6}{'top1':>7}{'macroF1':>9}{'±sd':>7}"
          + "".join(f"{'AUC ' + c:>13}" for c in GPROTEIN_CLASSES) + f"{'>null':>7}", flush=True)
    for name, E in cands.items():
        X = E[li]
        cv = cross_validate(baseline_logreg(X, Y), Y, G, Ys, CV_FOLDS, a.repeats)
        sl, oof = cv["metrics"], cv["oof"]
        ml = multilabel_cv(X, P, Y, G, CV_FOLDS, a.repeats)["metrics"]
        oofs[name] = oof
        bootf1[name] = np.array([_macro_f1(oof, Y, ix) for ix in boots])
        n_above = sum(ml[c]["auroc"] > ml[c]["auroc_null95"] for c in ml)
        rows[name] = {
            "dim": int(X.shape[1]), "top1": sl["top1_hit"], "macro_f1": sl.get("macro_f1"),
            "top1_mean": sl.get("top1_hit_repeat_mean"), "top1_sd": sl.get("top1_hit_repeat_sd"),
            "macro_f1_mean": sl.get("macro_f1_repeat_mean"), "macro_f1_sd": sl.get("macro_f1_repeat_sd"),
            "auroc": {c: ml[c]["auroc"] for c in ml}, "auroc_null95": {c: ml[c]["auroc_null95"] for c in ml},
            "ap_lift": {c: ml[c]["ap_lift"] for c in ml}, "n_families_above_null": int(n_above),
            "exploratory": name == EXPLORATORY, "control": name == CONTROL,
        }
        print(f"{name:<20}{X.shape[1]:>6}{sl['top1_hit']:>7.3f}{sl['macro_f1_repeat_mean']:>9.3f}{sl['macro_f1_repeat_sd']:>7.3f}"
              + "".join(f"{ml[c]['auroc']:>13.3f}" if c in ml else f"{'n/a':>13}" for c in GPROTEIN_CLASSES)
              + f"{n_above:>5}/4", flush=True)

    # uncertainty: family-level bootstrap interval and paired difference to the whole-sequence vector
    print("\nmacro-F1 uncertainty (family-level bootstrap; whole families resampled)")
    print(f"{'representation':<20}{'macroF1 95% interval':>26}{'diff vs whole [95% interval]':>34}")
    for name in cands:
        b = bootf1[name]
        lo, hi = np.nanpercentile(b, [2.5, 97.5])
        d = b - bootf1["whole"]
        dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
        rows[name]["macro_f1_boot95"] = [float(lo), float(hi)]
        rows[name]["diff_vs_whole"] = {"mean": float(np.nanmean(d)), "boot95": [float(dlo), float(dhi)]}
        sig = "  (interval excludes 0)" if (dlo > 0 or dhi < 0) and name != "whole" else ""
        print(f"{name:<20}{f'[{lo:.3f}, {hi:.3f}]':>26}{f'{np.nanmean(d):+.3f} [{dlo:+.3f}, {dhi:+.3f}]':>34}{sig}")

    selected, reason = select(rows)
    best_main = max((k for k in rows if k not in (CONTROL, EXPLORATORY)), key=lambda k: rows[k]["macro_f1_mean"])
    if best_main in bootf1:
        print(f"\npaired difference of every main-set candidate to {best_main} (family-level bootstrap)")
        for name in cands:
            if name in (best_main, CONTROL):
                continue
            d = bootf1[name] - bootf1[best_main]
            dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
            print(f"  {name:<20}{np.nanmean(d):+.3f} [{dlo:+.3f}, {dhi:+.3f}]")

    OUTPUT_DIR.mkdir(exist_ok=True)
    out = {"candidates": rows, "rule": RULE, "repeats": a.repeats, "bootstrap": a.boot,
           "best_main_set": best_main, "selected": selected, "selection_reason": reason}
    (OUTPUT_DIR / "region_ablation.json").write_text(json.dumps(out, indent=2))
    print(f"\nrule: {RULE}")
    print(f"selected: {selected}  ({reason})")
    print(f"  ->  $env:AGENTGPCR_REPR='{selected}'")
    if CONTROL in rows:
        print(f"control check: {CONTROL} macro-F1 = {rows[CONTROL]['macro_f1_mean']:.3f}, "
              f"families above null = {rows[CONTROL]['n_families_above_null']}/4")
    print(f"-> {OUTPUT_DIR / 'region_ablation.json'}")


if __name__ == "__main__":
    main()
