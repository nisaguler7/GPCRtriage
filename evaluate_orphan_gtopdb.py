"""
evaluate_orphan_gtopdb.py - score the orphan predictions against GtoPdb's OWN curated primary
coupling for those same orphans.

    python evaluate_orphan_gtopdb.py
    python evaluate_orphan_gtopdb.py --xlsx data/raw/GPCR-G_protein_couplings.xlsx

Why this test set exists at all
  In GtoPdb, "orphan" means no known endogenous LIGAND. It does not mean the G protein coupling is
  unknown: a receptor can sit in the "Class A orphans" family and still carry a curated primary
  transducer annotation. data/import_gproteindb_xlsx.py excludes those rows from training twice over
  (once by our orphan list, once by the file's orphan family), which is correct - but it also means
  the pipeline was discarding curated ground truth for exactly the quantity it predicts.
  Those receptors are therefore a genuine held-out set: never trained on, yet annotated.

  This replaced the time-split test in evaluate_retrospective.py, which turned out to be impossible
  here - that file's docstring records why.

What is reported
  strict hit    the predicted class is one of GtoPdb's PRIMARY couplings for that orphan
  lenient hit   primary or secondary
  conformal     the conformal set overlaps the primary couplings
  flag overlap  the multi-label family candidates overlap the primary couplings
  baselines     a random guess given how many families are annotated per receptor, and the trivial
                "always predict Gi/o" rule - which is the bar that matters, because Gi/o dominates
  by tier       so that a confident mistake is visible rather than averaged away
  Wilson intervals throughout: this set is small (around 17 receptors), and a difference of two or
  three receptors moves the point estimate a lot. Do not quote the hit rate without the interval.

Independence caveat, measured and printed
  GtoPdb curates these annotations from published work, and data/experimental_coupling.csv holds
  several of the same published assay datasets, which evaluate_external.py already scores against.
  The two validations therefore overlap. The script counts how many of the scored receptors also
  appear there, so the overlap is stated rather than assumed away.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_DIR, RAW_DIR, OUTPUT_DIR, GPROTEIN_CLASSES
from evaluate_external import wilson

DEFAULT_XLSX = RAW_DIR / "GPCR-G_protein_couplings.xlsx"
PRED_PATH = OUTPUT_DIR / "orphan_predictions.csv"


def gtopdb_orphan_truth(xlsx: Path, orphan_names: set[str]) -> dict:
    """{entry_name: (primary set, secondary set)} for orphans that GtoPdb annotates with a primary."""
    g = pd.read_excel(xlsx, sheet_name="GtoPdb")
    g.columns = [str(c).replace("\n", " ") for c in g.columns]
    need = {"UniProt", "Class"} | {f"1'-2' {c}" for c in GPROTEIN_CLASSES}
    if not need <= set(g.columns):
        raise SystemExit(f"{xlsx.name}: unexpected columns; missing {sorted(need - set(g.columns))}")
    g = g[g["Class"].astype(str).str.startswith("A")]
    out = {}
    for _, r in g.iterrows():
        name = f"{str(r['UniProt']).lower()}_human"
        if name not in orphan_names:
            continue
        prim = {c for c in GPROTEIN_CLASSES if r[f"1'-2' {c}"] == 1}
        sec = {c for c in GPROTEIN_CLASSES if r[f"1'-2' {c}"] == 2}
        if prim:
            out[name] = (prim, sec)
    return out


def experimental_overlap(names: set[str]) -> dict:
    """How many of the scored orphans also appear in data/experimental_coupling.csv (which
    evaluate_external.py scores against), so the two tests' overlap is stated, not assumed."""
    p = DATA_DIR / "experimental_coupling.csv"
    if not p.exists():
        return {"available": False}
    exp = pd.read_csv(p)
    from data.data_fetcher import load_orphan_list
    acc = {o["entry_name"]: o["accession"] for o in load_orphan_list()}
    want = {acc[n] for n in names if acc.get(n)}
    present = set(exp.loc[exp["is_orphan"] == True, "uniprot_id"]) & want      # noqa: E712
    return {"available": True, "n_scored": len(names), "n_also_in_experimental": len(present),
            "fraction": round(len(present) / max(len(names), 1), 3)}


def main(a):
    from data.data_fetcher import load_orphan_list

    xlsx = Path(a.xlsx) if a.xlsx else DEFAULT_XLSX
    if not xlsx.exists():
        raise SystemExit(
            f"{xlsx} not found. It is GPCRdb's open coupling download and data/raw/ is not committed:\n"
            "  https://github.com/protwis/gpcrdb_data/raw/master/g_protein_data/"
            "GPCR-G_protein_couplings.xlsx\n"
            "Save it there (or pass --xlsx) and run again.")
    if not PRED_PATH.exists():
        raise SystemExit(f"{PRED_PATH} not found. Run `python predict_orphans.py` first.")

    orphan_names = {o["entry_name"] for o in load_orphan_list()}
    truth = gtopdb_orphan_truth(xlsx, orphan_names)
    pred = pd.read_csv(PRED_PATH)
    pred = pred[pred["status"] == "predicted"].set_index("entry_name")
    print(f"[orphan-gtopdb] {len(orphan_names)} orphans in our list; {len(truth)} of them carry a "
          f"GtoPdb primary coupling; {len(pred)} have a prediction")

    rows = []
    for name, (prim, sec) in sorted(truth.items()):
        if name not in pred.index:
            continue
        p = pred.loc[name]
        cls = str(p["predicted_class"])
        cset = {c for c in GPROTEIN_CLASSES if c in str(p["conformal_set"])}
        cand = {c for c in GPROTEIN_CLASSES if c in str(p.get("family_candidates", "") or "")}
        rows.append({"entry_name": name, "gene": p["gene"], "tier": int(p["tier"]),
                     "predicted": cls, "confidence": round(float(p["confidence"]), 4),
                     "gtopdb_primary": "|".join(sorted(prim)),
                     "gtopdb_secondary": "|".join(sorted(sec)),
                     "n_primary": len(prim),
                     "strict_hit": cls in prim, "lenient_hit": cls in (prim | sec),
                     "conformal_overlap": bool(cset & prim), "flag_overlap": bool(cand & prim),
                     "nearest_labelled": p.get("nearest_labelled", ""),
                     "nearest_sim": p.get("nearest_sim", np.nan)})
    d = pd.DataFrame(rows)
    if d.empty:
        raise SystemExit("No orphan has both a GtoPdb primary coupling and a prediction.")

    n = len(d)
    gi_rate = float(d["gtopdb_primary"].str.contains("Gi/o", regex=False).mean())
    summary = {
        "n": n, "xlsx": xlsx.name,
        "strict_hit": float(d["strict_hit"].mean()),
        "strict_hit_ci95": wilson(int(d["strict_hit"].sum()), n),
        "lenient_hit": float(d["lenient_hit"].mean()),
        "lenient_hit_ci95": wilson(int(d["lenient_hit"].sum()), n),
        "conformal_overlap": float(d["conformal_overlap"].mean()),
        "flag_overlap": float(d["flag_overlap"].mean()),
        "chance_random_guess": float((d["n_primary"] / len(GPROTEIN_CLASSES)).mean()),
        "always_Gi/o": gi_rate, "always_Gi/o_ci95": wilson(int(round(gi_rate * n)), n),
        "beats_always_Gi/o": bool(d["strict_hit"].mean() > gi_rate),
        "by_tier": {int(t): {"n": len(g), "strict_hit": float(g["strict_hit"].mean()),
                             "strict_hit_ci95": wilson(int(g["strict_hit"].sum()), len(g))}
                    for t, g in d.groupby("tier")},
        "independence": experimental_overlap(set(d["entry_name"])),
        "caveat": ("GtoPdb curates these annotations from published work and "
                   "data/experimental_coupling.csv holds some of the same datasets, so this test is "
                   "not fully independent of evaluate_external.py. With n around 17 the Wilson "
                   "interval overlaps the always-Gi/o baseline; report the interval, not the point."),
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    d.to_csv(OUTPUT_DIR / "orphan_gtopdb_validation.csv", index=False)
    (OUTPUT_DIR / "orphan_gtopdb_validation.json").write_text(
        json.dumps(summary, indent=2, default=float))

    print(f"\n=== {n} orphans excluded from training, scored against GtoPdb's own annotation ===")
    print(d[["gene", "tier", "predicted", "gtopdb_primary", "gtopdb_secondary", "strict_hit",
             "confidence"]].to_string(index=False))
    s = summary
    print(f"\nstrict hit        : {s['strict_hit']:.3f}  CI95 {s['strict_hit_ci95']}")
    print(f"lenient hit       : {s['lenient_hit']:.3f}  CI95 {s['lenient_hit_ci95']}")
    print(f"conformal overlap : {s['conformal_overlap']:.3f}")
    print(f"family flag       : {s['flag_overlap']:.3f}")
    print(f"\nbaselines: random guess {s['chance_random_guess']:.3f} | "
          f"always Gi/o {s['always_Gi/o']:.3f} CI95 {s['always_Gi/o_ci95']}")
    lo_model, hi_gi = s["strict_hit_ci95"][0], s["always_Gi/o_ci95"][1]
    if not s["beats_always_Gi/o"]:
        print("  -> the model does NOT beat the trivial always-Gi/o rule on this set.")
    elif lo_model <= hi_gi:
        print("  -> above the always-Gi/o rule, but the intervals OVERLAP: encouraging, "
              "not decisive. Say so.")
    else:
        print("  -> above the always-Gi/o rule with non-overlapping intervals.")
    print("\nby tier (a confident mistake is worth more attention than the average):")
    for t, v in s["by_tier"].items():
        print(f"  tier {t}: {v['strict_hit']:.3f}  CI95 {v['strict_hit_ci95']}  (n={v['n']})")
    wrong = d[~d["strict_hit"]].sort_values("confidence", ascending=False)
    if len(wrong):
        print("\nmisses, most confident first:")
        for r in wrong.itertuples():
            print(f"  {r.gene:<10} tier {r.tier}  predicted {r.predicted:<7} "
                  f"GtoPdb {r.gtopdb_primary:<22} confidence {r.confidence:.3f}"
                  + ("   (it is GtoPdb's SECONDARY)" if r.lenient_hit else ""))
    ind = s["independence"]
    if ind.get("available"):
        print(f"\nindependence: {ind['n_also_in_experimental']}/{ind['n_scored']} of these receptors "
              f"also appear in data/experimental_coupling.csv, which evaluate_external.py scores "
              f"against - the two tests are not independent.")
    print(f"\n-> {OUTPUT_DIR / 'orphan_gtopdb_validation.csv'}")
    print(f"-> {OUTPUT_DIR / 'orphan_gtopdb_validation.json'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--xlsx", default="", help=f"GPCRdb coupling xlsx (default: {DEFAULT_XLSX})")
    main(p.parse_args())
