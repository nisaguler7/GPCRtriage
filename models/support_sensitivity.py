"""
models/support_sensitivity.py
Sensitivity of the multi-label family heads to the definition of "experimentally supported":
a family counts as a coupling-positive for a LABELLED receptor when the curated GtoPdb labels (primary or
secondary) say so, or when it was detected by at least MIN_LABS independent laboratories.

    python -m models.support_sensitivity                 # MIN_LABS = none | 1 | 2 | 3

For every definition the heads are re-fitted with the representation set in $env:AGENTGPCR_REPR and reported
  * in the family-grouped CV: positives per family, AUROC, null95, AP / prevalence
    (the positives differ between definitions, so CV numbers are NOT directly comparable between rows);
  * on the orphans with experimental data (fixed test set, never used for training): per family the number of
    assay-detected orphans, flagged orphans, both, and the AUROC of the family score.
The default (>= 2 laboratories) was fixed in advance and is NOT chosen from this table; it is reported to show how
much the conclusions depend on the definition.
Output: outputs/support_sensitivity.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_DIR, DATA_DIR, CV_FOLDS, CV_REPEATS, GPROTEIN_CLASSES

SETTINGS = [("GtoPdb only", None), (">= 1 lab", 1), (">= 2 labs (default)", 2), (">= 3 labs", 3)]


def lab_of(assay: str) -> str:
    return str(assay).split("-")[0]


def support_matrix(exp: pd.DataFrame, uniprots: list, min_labs: int | None) -> np.ndarray:
    """(n, C) 0/1: family detected for the labelled receptor by >= min_labs distinct laboratories."""
    M = np.zeros((len(uniprots), len(GPROTEIN_CLASSES)), np.float32)
    if min_labs is None:
        return M
    pos = {u: i for i, u in enumerate(uniprots)}
    e = exp[~exp["is_orphan"].astype(bool)].copy()
    e["lab"] = e["assay"].map(lab_of)
    for c, fam in enumerate(GPROTEIN_CLASSES):
        d = e[e[fam] == 1]
        for acc, g in d.groupby("uniprot_id"):
            if acc in pos and g["lab"].nunique() >= min_labs:
                M[pos[acc], c] = 1.0
    return M


def external_table(heads, o_embs, o_uniprot, o_pseudogene, exp: pd.DataFrame) -> dict:
    """Per-family evaluation of the family scores on the orphans with experimental data."""
    from evaluate_external import evaluate_families
    fam_p = heads.predict_proba(o_embs)
    e = exp[exp["is_orphan"].astype(bool)]
    rows = []
    for i, acc in enumerate(o_uniprot):
        if o_pseudogene[i]:
            continue
        g = e[e["uniprot_id"] == acc]
        det = [c for c in GPROTEIN_CLASSES if (g[c] == 1).any()] if len(g) else []
        if not det:
            continue
        flags = [GPROTEIN_CLASSES[c] for c in heads.thresholds if fam_p[i, c] >= heads.thresholds[c]]
        r = {"uniprot_id": acc, "detected": "|".join(det), "family_candidates": "|".join(flags)}
        r.update({f"fam_p_{c}": float(fam_p[i, k]) for k, c in enumerate(GPROTEIN_CLASSES)})
        rows.append(r)
    return evaluate_families(pd.DataFrame(rows)) if rows else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=CV_REPEATS)
    a = ap.parse_args()

    from data.feature_engineering import load_feature_store
    from models.multilabel import fit_heads, coupling_positives
    st = load_feature_store()
    rj = OUTPUT_DIR / "representation.json"
    if rj.exists():
        tr = json.loads(rj.read_text())
        if tr["repr"] != st["repr"]:
            raise SystemExit(f"Models were trained with representation '{tr['repr']}' but this run uses "
                             f"'{st['repr']}'. Set $env:AGENTGPCR_REPR='{tr['repr']}'.")
    p = DATA_DIR / "experimental_coupling.csv"
    if not p.exists():
        raise SystemExit(f"{p} not found (python -m data.import_experimental_coupling ...).")
    exp = pd.read_csv(p)
    li, Y, Ys, G = st["label_idx"], st["Y"], st["Ys"], st["groups"]
    uniprots = [st["uniprot"][i] for i in li]
    X = st["no_embs"]
    out = {}
    for name, ml in SETTINGS:
        M = support_matrix(exp, uniprots, ml)
        P = coupling_positives(Y, Ys, M)
        heads, mlab = fit_heads(X, P, Y, G, CV_FOLDS, a.repeats)
        ext = external_table(heads, st["o_embs"], st["o_uniprot"], st["o_pseudogene"], exp)
        out[name] = {"min_labs": ml, "n_experimental_only": int(((M > 0) & ((Y + Ys) == 0)).sum()),
                     "cv": mlab["metrics"], "external": ext, "flagged": [GPROTEIN_CLASSES[c] for c in heads.thresholds]}
        m = out[name]
        print(f"\n=== {name}: positives {dict(zip(GPROTEIN_CLASSES, P.sum(0).astype(int).tolist()))} "
              f"(experimental-only {m['n_experimental_only']}) ===", flush=True)
        print(f"{'family':<8}{'CV AUROC':>9}{'null95':>8}{'AP/prev':>9}   |  orphans: {'detected':>8}{'flagged':>8}{'both':>6}  AUROC [95% bootstrap]")
        for fam in GPROTEIN_CLASSES:
            c = mlab["metrics"].get(fam)
            e = ext.get(fam)
            left = f"{fam:<8}{c['auroc']:>9.2f}{c['auroc_null95']:>8.2f}{c['ap_lift']:>9.2f}" if c else f"{fam:<8}{'n/a':>9}{'':>8}{'':>9}"
            if e:
                au = f"{e['auroc']:.2f} {e['auroc_ci95']}" if e.get("auroc") is not None else "not evaluated"
                right = f"   |  {e['detected']:>8}/{e['n']:<3}{e['flagged']:>5}{e['flagged_and_detected']:>6}  {au}"
            else:
                right = ""
            print(left + right)
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "support_sensitivity.json").write_text(json.dumps(out, indent=2, default=float))
    print("\nCV rows use different positives per definition and are not comparable with each other; the default "
          "(>= 2 laboratories) was fixed in advance.")
    print(f"-> {OUTPUT_DIR / 'support_sensitivity.json'}")


if __name__ == "__main__":
    main()
