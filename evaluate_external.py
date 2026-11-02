"""
evaluate_external.py - independent check of the orphan predictions against EXPERIMENTAL G protein-coupling
assays (data/experimental_coupling.csv). Orphans are never used for training, so this is a true hold-out.

    python evaluate_external.py            # uses outputs/orphan_predictions.csv

Reported (overall, per assay, per confidence tier):
  lenient hit  predicted class is among the families an assay detected for that receptor
  strict hit   predicted class equals the assay-reported primary family
  chance       expected lenient hit of a random guess given the number of detected families per receptor,
               and the hit rate of the trivial rule "always Gi/o"
  conformal    fraction of receptors whose conformal set overlaps the detected families
Notes: absence of a detected family is not proof of non-coupling; broad (promiscuous) receptors inflate the
lenient hit, hence the chance baseline and the subset with <= 2 detected families.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_DIR, OUTPUT_DIR, GPROTEIN_CLASSES


def _conf_set(s: str) -> set:
    return {c for c in GPROTEIN_CLASSES if c in str(s)}


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [float("nan"), float("nan")]
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(float(c - h), 3), round(float(c + h), 3)]


def evaluate_families(d: pd.DataFrame, n_boot: int = 1000, min_each: int = 5, seed: int = 0) -> dict:
    """Multi-label check: for each G protein family, does the family score (fam_p_*) rank the orphans for which
    the assays DETECTED that family above the others, and does the candidate flag agree with the assays?
    A family is evaluated only if it has >= min_each detected and >= min_each not-detected orphans. 'Not detected'
    is not proof of non-coupling. Interval: bootstrap over receptors."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    out = {}
    for c in GPROTEIN_CLASSES:
        col = f"fam_p_{c}"
        if col not in d or d[col].isna().all():
            continue
        y = d["detected"].str.split("|").apply(lambda xs: c in xs).to_numpy()
        s = d[col].to_numpy(float)
        flag = d["family_candidates"].fillna("").str.split("|").apply(lambda xs: c in xs).to_numpy()
        r = {"n": int(len(y)), "detected": int(y.sum()), "flagged": int(flag.sum()),
             "flagged_and_detected": int((flag & y).sum()),
             "precision_of_flag": float((flag & y).sum() / flag.sum()) if flag.sum() else float("nan"),
             "recall_of_flag": float((flag & y).sum() / y.sum()) if y.sum() else float("nan"),
             "base_rate": float(y.mean())}
        # rank-based check: how many of the k highest-scoring orphans of this set were detected by the assays
        order = np.argsort(-s, kind="stable")
        r["top_k"] = {str(k): {"hits": int(y[order[:k]].sum()), "k": k, "expected_by_chance": round(k * float(y.mean()), 2)}
                      for k in (3, 5, 10) if k <= len(y)}
        if y.sum() >= min_each and (~y).sum() >= min_each:
            r["auroc"] = float(roc_auc_score(y, s))
            bs = []
            for _ in range(n_boot):
                ix = rng.integers(0, len(y), len(y))
                if 0 < y[ix].sum() < len(ix):
                    bs.append(roc_auc_score(y[ix], s[ix]))
            r["auroc_ci95"] = [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
        else:
            r["auroc"] = None
            r["note"] = f"not evaluated (needs >= {min_each} detected and >= {min_each} not detected)"
        out[c] = r
    return out


def evaluate(pred: pd.DataFrame, exp: pd.DataFrame, assays=None) -> tuple[pd.DataFrame, dict]:
    exp = exp[exp["is_orphan"]]
    if assays:
        exp = exp[exp["assay"].isin(assays)]
    rows = []
    for acc, g in exp.groupby("uniprot_id"):
        p = pred[(pred["uniprot_id"] == acc) & (pred["status"] == "predicted")]
        if p.empty:
            continue
        p = p.iloc[0]
        supp = {c for c in GPROTEIN_CLASSES if (g[c] == 1).any()}
        if not supp:
            continue
        prim = g["primary_family"].replace("", np.nan).dropna()
        modal = set()
        if len(prim):
            vc = prim.value_counts()
            modal = set(vc[vc == vc.max()].index)
        cs = _conf_set(p["conformal_set"])
        rows.append({"gene": p["gene"], "uniprot_id": acc, "tier": p["tier"], "predicted": p["predicted_class"],
                     "detected": "|".join(sorted(supp)), "n_detected": len(supp),
                     "assay_primary": "|".join(sorted(modal)), "assays": "|".join(sorted(g["assay"].unique())),
                     "lenient_hit": p["predicted_class"] in supp,
                     "strict_hit": (p["predicted_class"] in modal) if modal else np.nan,
                     "conformal_overlap": bool(cs & supp), "conformal_size": len(cs),
                     "gi_o_hit": "Gi/o" in supp, "gi_o_strict": ("Gi/o" in modal) if modal else np.nan,
                     "family_candidates": p.get("family_candidates", ""),
                     **{f"fam_p_{c}": p.get(f"fam_p_{c}", np.nan) for c in GPROTEIN_CLASSES}})
    d = pd.DataFrame(rows)
    if d.empty:
        return d, {"n": 0}

    def summ(x):
        s = {"n": int(len(x)), "lenient_hit": float(x["lenient_hit"].mean()),
             "chance_lenient": float((x["n_detected"] / 4).mean()),
             "always_Gi/o_hit": float(x["gi_o_hit"].mean()),
             "conformal_overlap": float(x["conformal_overlap"].mean()),
             "mean_conformal_size": float(x["conformal_size"].mean())}
        s["lenient_hit_ci95"] = wilson(int(x["lenient_hit"].sum()), len(x))
        st = x["strict_hit"].dropna()
        if len(st):
            s["strict_hit"], s["n_strict"] = float(st.astype(float).mean()), int(len(st))
            s["strict_hit_ci95"] = wilson(int(st.astype(float).sum()), len(st))
            s["always_Gi/o_strict"] = float(x["gi_o_strict"].dropna().astype(float).mean())
        return s
    out = {"overall": summ(d), "informative_<=2_detected": summ(d[d["n_detected"] <= 2]) if (d["n_detected"] <= 2).any() else {"n": 0},
           "by_tier": {str(int(t)): summ(g) for t, g in d.groupby("tier") if pd.notna(t)}, "by_assay": {}}
    for a in sorted({x for s in d["assays"] for x in s.split("|")}):
        out["by_assay"][a] = summ(d[d["assays"].str.contains(a, regex=False)])
    return d, out


if __name__ == "__main__":
    pred = pd.read_csv(OUTPUT_DIR / "orphan_predictions.csv")
    exp = pd.read_csv(DATA_DIR / "experimental_coupling.csv")
    d, out = evaluate(pred, exp)
    if d.empty:
        raise SystemExit("No orphan with both a prediction and experimental data.")
    d.to_csv(OUTPUT_DIR / "external_validation.csv", index=False)
    out["families"] = evaluate_families(d)
    (OUTPUT_DIR / "external_validation.json").write_text(json.dumps(out, indent=2))
    o = out["overall"]
    print(f"\n=== external validation on {o['n']} orphans with experimental coupling data ===")
    print(f"lenient hit      : {o['lenient_hit']:.3f} CI95 {o['lenient_hit_ci95']}   (random guess ~{o['chance_lenient']:.3f}; always-Gi/o rule {o['always_Gi/o_hit']:.3f})")
    if "strict_hit" in o:
        print(f"strict hit       : {o['strict_hit']:.3f} CI95 {o['strict_hit_ci95']}   (n={o['n_strict']}; assay primary family; always-Gi/o rule {o['always_Gi/o_strict']:.3f})")
    print(f"conformal overlap: {o['conformal_overlap']:.3f}   (mean set size {o['mean_conformal_size']:.2f})")
    i = out["informative_<=2_detected"]
    if i.get("n"):
        print(f"receptors with <=2 detected families (n={i['n']}): lenient {i['lenient_hit']:.3f} (chance {i['chance_lenient']:.3f}, always-Gi/o {i['always_Gi/o_hit']:.3f}); strict {i.get('strict_hit', float('nan')):.3f} (always-Gi/o {i.get('always_Gi/o_strict', float('nan')):.3f})")
    print("by tier  :", {t: (v["n"], round(v["lenient_hit"], 3)) for t, v in out["by_tier"].items()}, "(n, lenient hit)")
    print("by assay :", {a: (v["n"], round(v["lenient_hit"], 3)) for a, v in out["by_assay"].items()})
    print("\nmulti-label check (family score vs assay-detected families; 'not detected' is not proof of non-coupling)")
    print(f"{'family':<8}{'detected':>9}{'flagged':>8}{'both':>6}{'prec(flag)':>11}{'rec(flag)':>10}{'base':>6}  AUROC [95% bootstrap]")
    for c, v in out["families"].items():
        au = (f"{v['auroc']:.2f} {v['auroc_ci95']}" if v.get("auroc") is not None else v.get("note", ""))
        print(f"{c:<8}{v['detected']:>6}/{v['n']:<3}{v['flagged']:>8}{v['flagged_and_detected']:>6}"
              f"{v['precision_of_flag']:>11.2f}{v['recall_of_flag']:>10.2f}{v['base_rate']:>6.2f}  {au}")
    print(f"\nrank-based check: assay-detected orphans among the k highest-scoring of the {o['n']} orphans (chance = k x base rate)")
    print(f"{'family':<8}" + "".join(f"{'top-' + k:>16}" for k in ("3", "5", "10")))
    for c, v in out["families"].items():
        cells = []
        for k in ("3", "5", "10"):
            x = v.get("top_k", {}).get(k)
            cells.append(f"{x['hits']}/{x['k']} (chance {x['expected_by_chance']:.1f})" if x else "")
        print(f"{c:<8}" + "".join(f"{c_:>16}" for c_ in cells))
    print(f"-> {OUTPUT_DIR / 'external_validation.csv'}")
