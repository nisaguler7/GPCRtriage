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


def gtopdb_orphan_truth(xlsx: Path, name_of_acc: dict[str, str]) -> dict:
    """{entry_name: (primary set, secondary set)} for orphans that GtoPdb annotates with a primary.

    Receptors are matched on the UNIPROT ACCESSION, never on a name. The file carries two
    identifier columns - 'UniProt', which is UniProt's own mnemonic, and 'Uniprot', the accession -
    and this function used to rebuild an entry name from the mnemonic and look it up in our orphan
    list, which names receptors the way GPCRdb does. The two naming systems disagree for 13 of
    these receptors (bb3 / brs3, gpr65 / psyr, gpr68 / ogr1, gpr183 / gp183, mas1 / mas, the four
    mrgprx / mrgx, and others), so 13 orphans that DO carry a curated primary coupling were silently
    dropped from this held-out set: it was 17 receptors where it should be 30. Resolving on the
    accession is also what the Methods says is done everywhere else.
    """
    g = pd.read_excel(xlsx, sheet_name="GtoPdb")
    g.columns = [str(c).replace("\n", " ") for c in g.columns]
    need = {"Uniprot", "Class"} | {f"1'-2' {c}" for c in GPROTEIN_CLASSES}
    if not need <= set(g.columns):
        raise SystemExit(f"{xlsx.name}: unexpected columns; missing {sorted(need - set(g.columns))}")
    g = g[g["Class"].astype(str).str.startswith("A")]
    out = {}
    for _, r in g.iterrows():
        name = name_of_acc.get(str(r["Uniprot"]).strip())
        if name is None:
            continue
        prim = {c for c in GPROTEIN_CLASSES if r[f"1'-2' {c}"] == 1}
        sec = {c for c in GPROTEIN_CLASSES if r[f"1'-2' {c}"] == 2}
        if prim:
            out[name] = (prim, sec)
    return out


def assay_detections() -> dict:
    """{uniprot_id: set of families any assay detected} from data/experimental_coupling.csv."""
    p = DATA_DIR / "experimental_coupling.csv"
    if not p.exists():
        return {}
    exp = pd.read_csv(p)
    out = {}
    for acc, g in exp.groupby("uniprot_id"):
        det = {c for c in GPROTEIN_CLASSES if (g[c] == 1).any()}
        if det:
            out[acc] = det
    return out


def _verdict(pred: str, prim: set, det: set | None) -> str:
    """Does the assay data back the model, GtoPdb, both or neither?

    A 'miss' against GtoPdb is only a model error if something independent agrees with GtoPdb. GPR75
    is the case that forced this column: the model called Gi/o at confidence 0.950, GtoPdb curates
    Gq/11, and the assay data in this project reports Gi/o - so the receptor is contested, not simply
    predicted wrongly. Reporting a bare hit rate would have hidden that.
    """
    if not det:
        return "no_assay_data"
    m, g = pred in det, bool(prim & det)
    return ("backs_both" if m and g else "backs_model" if m else
            "backs_gtopdb" if g else "backs_neither")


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

    orphans = load_orphan_list()
    orphan_names = {o["entry_name"] for o in orphans}
    acc_of = {o["entry_name"]: o["accession"] for o in orphans}
    det_of = assay_detections()
    name_of_acc = {a_: n for n, a_ in acc_of.items() if a_}
    truth = gtopdb_orphan_truth(xlsx, name_of_acc)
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
        det = det_of.get(acc_of.get(name, ""), set())
        rows.append({"entry_name": name, "gene": p["gene"], "tier": int(p["tier"]),
                     "assay_detected": "|".join(sorted(det)),
                     "assay_verdict": _verdict(cls, prim, det),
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
        "assay_verdicts": {k: int(v) for k, v in d["assay_verdict"].value_counts().items()},
        "n_with_assay_data": int((d["assay_verdict"] != "no_assay_data").sum()),
        "contested_misses": int(((~d["strict_hit"]) & (d["assay_verdict"] == "backs_model")).sum()),
        "caveat": ("GtoPdb curates these annotations from published work and "
                   "data/experimental_coupling.csv holds some of the same datasets, so this test is "
                   "not fully independent of evaluate_external.py - n_with_assay_data says how many "
                   "receptors the two share. With n around 17 the Wilson interval overlaps the "
                   "always-Gi/o baseline; report the interval, not the point. A miss whose "
                   "assay_verdict is backs_model is a contested receptor, not a model error."),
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
            note = ("   (it is GtoPdb's SECONDARY)" if r.lenient_hit else "")
            if r.assay_verdict == "backs_model":
                note += "   (CONTESTED: the assay data reports what the model predicted)"
            elif r.assay_verdict == "backs_gtopdb":
                note += "   (the assay data agrees with GtoPdb: a real model error)"
            print(f"  {r.gene:<10} tier {r.tier}  predicted {r.predicted:<7} "
                  f"GtoPdb {r.gtopdb_primary:<22} assays {r.assay_detected or '-':<10} "
                  f"confidence {r.confidence:.3f}{note}")
    print(f"\nassay cross-check: {s['assay_verdicts']}")
    print(f"  {s['n_with_assay_data']}/{n} of these receptors also have assay data, so this test is "
          "NOT independent of evaluate_external.py.")
    if s["contested_misses"]:
        print(f"  {s['contested_misses']} of the {int((~d['strict_hit']).sum())} misses are CONTESTED "
              "- the assay data reports the model's class, not GtoPdb's. The strict hit rate above "
              "treats them as errors, so it is a lower bound.")
    print(f"\n-> {OUTPUT_DIR / 'orphan_gtopdb_validation.csv'}")
    print(f"-> {OUTPUT_DIR / 'orphan_gtopdb_validation.json'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--xlsx", default="", help=f"GPCRdb coupling xlsx (default: {DEFAULT_XLSX})")
    main(p.parse_args())
