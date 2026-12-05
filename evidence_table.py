"""
evidence_table.py - what each source says about each receptor, side by side, with citations.

    python evidence_table.py                    # all predicted orphans
    python evidence_table.py --receptor GPR75   # one receptor, in full
    python evidence_table.py --disagreements    # only the rows where the sources disagree

Three sources are kept SEPARATE and never merged into one "truth":
  model    this pipeline's fused prediction, with tier, confidence, conformal set and the
           multi-label family flags
  GtoPdb   the curated primary/secondary transducer annotation, with the GtoPdb object URL. In
           GtoPdb "orphan" means no known endogenous LIGAND, so an orphan can still be annotated.
  assays   every individual measurement in data/experimental_coupling.csv, one line per assay, with
           its laboratory, the families it detected, its DOI, and whether a physiological or a
           surrogate ligand was used

Why per-assay and not a merged set
  Collapsing the assays into one set of families makes a single ligand-free reading look like
  settled fact. GPR75 is the case in point: the model predicts Gi/o, GtoPdb curates Gq/11, and the
  only assay is Lambert's RGB-GDP_Econst - a CONSTITUTIVE-activity measurement with no ligand
  (phys_surr empty), from one laboratory, doi:10.1371/journal.pone.0247743. That is a different
  claim from a ligand-driven cognate coupling, so the table shows the assay, the DOI and the ligand
  field and lets the reader weigh it. 'Unpublished' appears in the DOI column for some rows and is
  printed as-is rather than quietly dropped.

Outputs
  outputs/evidence_table.csv     one row per receptor (wide; the agreement columns)
  outputs/evidence_sources.csv   one row per (receptor, assay) with the DOI - the citable form
  outputs/evidence_table.md      readable per-receptor dossier for the supplement
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_DIR, RAW_DIR, OUTPUT_DIR, GPROTEIN_CLASSES

PRED_PATH = OUTPUT_DIR / "orphan_predictions.csv"
EXP_PATH = DATA_DIR / "experimental_coupling.csv"
DEFAULT_XLSX = RAW_DIR / "GPCR-G_protein_couplings.xlsx"
GTOPDB_URL = "https://www.guidetopharmacology.org/GRAC/ObjectDisplayForward?objectId={}"


def _fams(row, codes) -> set:
    return {c for c in GPROTEIN_CLASSES if row.get(f"1'-2' {c}") in codes}


def gtopdb_annotation(xlsx: Path, name_of_acc: dict[str, str] | None = None) -> dict:
    """{entry_name: {'primary','secondary','url'}} for every Class A row in the GtoPdb tab.

    Keyed on the UNIPROT ACCESSION where a mapping is given, because the file's 'UniProt' column is
    UniProt's mnemonic and our entry names follow GPCRdb: the two disagree for 13 orphans (bb3 /
    brs3, gpr65 / psyr, gpr68 / ogr1, the four mrgprx / mrgx, and others), and rebuilding a name
    from the mnemonic silently lost their curated annotation. Without a mapping the old behaviour
    is kept, so a caller that has no orphan list still gets the labelled receptors.
    """
    g = pd.read_excel(xlsx, sheet_name="GtoPdb")
    g.columns = [str(c).replace("\n", " ") for c in g.columns]
    g = g[g["Class"].astype(str).str.startswith("A")]
    out = {}
    for _, r in g.iterrows():
        name = (name_of_acc or {}).get(str(r.get("Uniprot", "")).strip())
        if name is None:
            name = f"{str(r['UniProt']).lower()}_human"
        tid = r.get("IUPHAR TargetID")
        out[name] = {"primary": _fams(r, {1}), "secondary": _fams(r, {2}),
                     "family": str(r.get("Family", "")),
                     "url": GTOPDB_URL.format(int(tid)) if pd.notna(tid) else ""}
    return out


def assay_rows(acc: str) -> pd.DataFrame:
    if not EXP_PATH.exists():
        return pd.DataFrame()
    e = pd.read_csv(EXP_PATH)
    return e[e["uniprot_id"] == acc].copy()


def structure_observations() -> dict:
    """{entry_name: (families observed, 'Gs: 8U8F,8WW2; ...')} from evaluate_structures.py.

    A fourth source, and the only one that observes the partner rather than inferring or measuring
    it. Written by evaluate_structures.py; absent until that has been run.
    """
    p = OUTPUT_DIR / "structure_validation.csv"
    if not p.exists():
        return {}
    s = pd.read_csv(p)
    return {r["entry_name"]: (set(str(r["observed"]).split("|")) - {"", "nan"},
                              str(r["observed_pdb"] or ""))
            for _, r in s.iterrows()}


def _agree(a: set, b: set) -> str:
    if not a or not b:
        return "n/a"
    return "agree" if a & b else "disagree"


def main(a):
    from data.data_fetcher import load_orphan_list

    xlsx = Path(a.xlsx) if a.xlsx else DEFAULT_XLSX
    if not PRED_PATH.exists():
        raise SystemExit(f"{PRED_PATH} not found. Run `python predict_orphans.py` first.")
    if not xlsx.exists():
        raise SystemExit(
            f"{xlsx} not found (data/raw/ is not committed). Fetch GPCRdb's open download:\n"
            "  https://github.com/protwis/gpcrdb_data/raw/master/g_protein_data/"
            "GPCR-G_protein_couplings.xlsx")

    gto = gtopdb_annotation(
        xlsx, {o["accession"]: o["entry_name"] for o in load_orphan_list() if o["accession"]})
    struct = structure_observations()
    acc_of = {o["entry_name"]: o["accession"] for o in load_orphan_list()}
    exp_all = pd.read_csv(EXP_PATH) if EXP_PATH.exists() else pd.DataFrame()
    pred = pd.read_csv(PRED_PATH)
    pred = pred[pred["status"] == "predicted"]

    wide, long = [], []
    for _, p in pred.iterrows():
        name, gene = p["entry_name"], p["gene"]
        acc = acc_of.get(name, p.get("uniprot_id", ""))
        model = {str(p["predicted_class"])}
        cset = {c for c in GPROTEIN_CLASSES if c in str(p["conformal_set"])}
        flags = {c for c in GPROTEIN_CLASSES if c in str(p.get("family_candidates", "") or "")}
        g = gto.get(name, {})
        gprim, gsec = g.get("primary", set()), g.get("secondary", set())
        # Distance from the top class to the runner-up. A thin margin means the top-1 label is a
        # coin flip and should not be read as a claim: GPR65 is the only orphan below 0.05 (0.003)
        # and it is also the receptor whose top-1 most clearly disagrees with the assays.
        ps = sorted((float(p[f"p_{c}"]) for c in GPROTEIN_CLASSES if f"p_{c}" in p), reverse=True)
        margin = (ps[0] - ps[1]) if len(ps) > 1 else float("nan")

        rows = exp_all[exp_all["uniprot_id"] == acc] if len(exp_all) else pd.DataFrame()
        det, labs, dois, assays = set(), set(), set(), []
        for _, r in rows.iterrows():
            fam = {c for c in GPROTEIN_CLASSES if r[c] == 1}
            det |= fam
            labs.add(str(r["assay"]).split("-")[0])
            doi = str(r["doi"]) if pd.notna(r["doi"]) else ""
            dois.add(doi)
            assays.append({"assay": r["assay"], "families": "|".join(sorted(fam)) or "none detected",
                           "doi": doi, "ligand": ("" if pd.isna(r.get("phys_surr"))
                                                  else str(r["phys_surr"])),
                           "constitutive": "Econst" in str(r["assay"])})
            long.append({"entry_name": name, "gene": gene, "uniprot_id": acc,
                         "assay": r["assay"], "laboratory": str(r["assay"]).split("-")[0],
                         "detected": "|".join(sorted(fam)) or "none",
                         "doi": doi, "ligand_class": assays[-1]["ligand"],
                         "constitutive_activity_assay": assays[-1]["constitutive"]})

        stimulated = [x for x in assays if not x["constitutive"]]
        # "never assayed" and "assayed, nothing detected" are different facts and must not share a
        # label: the second is a negative measurement, and this project never treats absence of
        # detection as a negative label. Keep them apart in the output too.
        status = ("never_assayed" if not assays else
                  "detected" if det else "assayed_nothing_detected")
        sobs, spdb = struct.get(name, (set(), ""))
        wide.append({
            "entry_name": name, "gene": gene, "uniprot_id": acc,
            "model_prediction": "|".join(sorted(model)), "model_tier": int(p["tier"]),
            "model_confidence": round(float(p["confidence"]), 4),
            "model_conformal_set": "|".join(sorted(cset)),
            "model_family_flags": "|".join(sorted(flags)),
            "gtopdb_primary": "|".join(sorted(gprim)) or "",
            "gtopdb_secondary": "|".join(sorted(gsec)) or "",
            "gtopdb_family": g.get("family", ""), "gtopdb_url": g.get("url", ""),
            "structure_observed": "|".join(sorted(sobs)) or "", "structure_pdb": spdb,
            "structure_vs_top1": _agree(model, sobs),
            "assay_detected": "|".join(sorted(det)) or "", "assay_status": status,
            "assay_n_measurements": len(assays), "assay_n_labs": len(labs),
            "assay_n_ligand_stimulated": len(stimulated),
            "assay_dois": "|".join(sorted(x for x in dois if x)),
            "model_top1_margin": round(margin, 4),
            "model_vs_gtopdb": _agree(model, gprim | gsec),
            # Three agreement columns for the model, not one: the pipeline emits a top-1 class, a
            # conformal set and a set of family flags, and they do not always point the same way.
            # Judging it by top-1 alone understates it - against the assay data top-1 overlaps 24/28,
            # the conformal set 25/28 and the family flags 26/28, and every top-1 miss is covered by
            # one of the other two. The single-class reduction is the weak step, not the model.
            "top1_vs_assays": _agree(model, det),
            "conformal_vs_assays": _agree(cset, det),
            "flags_vs_assays": _agree(flags, det),
            "model_vs_assays": _agree(model, det),      # kept: top-1 only, for older readers
            "gtopdb_vs_assays": _agree(gprim | gsec, det),
        })

    w = pd.DataFrame(wide).sort_values("gene")
    l = pd.DataFrame(long)
    OUTPUT_DIR.mkdir(exist_ok=True)
    w.to_csv(OUTPUT_DIR / "evidence_table.csv", index=False)
    l.to_csv(OUTPUT_DIR / "evidence_sources.csv", index=False)

    sel = w
    if a.receptor:
        key = a.receptor.strip().lower()
        sel = w[(w["gene"].str.lower() == key) | (w["entry_name"].str.lower() == key)]
        if sel.empty:
            raise SystemExit(f"'{a.receptor}' is not among the {len(w)} predicted receptors.")
    elif a.disagreements:
        sel = w[(w["model_vs_gtopdb"] == "disagree") | (w["model_vs_assays"] == "disagree")
                | (w["gtopdb_vs_assays"] == "disagree")]

    print(f"[evidence] {len(w)} predicted receptors | {len(l)} individual assay measurements")
    print(f"[evidence] agreement counts")
    for col in ("model_vs_gtopdb", "gtopdb_vs_assays"):
        print(f"    {col:<20} " + str(w[col].value_counts().to_dict()))
    print(f"    assay_status         " + str(w["assay_status"].value_counts().to_dict()))
    # The pipeline has three outputs; report all three against the assays rather than only top-1.
    nd = w[w["assay_status"] == "detected"]
    if len(nd):
        print(f"[evidence] against the {len(nd)} receptors with assay detections, the pipeline's "
              "three outputs overlap them:")
        for col, lab in (("top1_vs_assays", "top-1 argmax"), ("conformal_vs_assays", "conformal set"),
                         ("flags_vs_assays", "family flags")):
            print(f"    {lab:<16} {int((nd[col] == 'agree').sum())}/{len(nd)}")
        miss_all = nd[(nd["top1_vs_assays"] != "agree") & (nd["conformal_vs_assays"] != "agree")
                      & (nd["flags_vs_assays"] != "agree")]
        print(f"    missed by ALL THREE: {len(miss_all)}"
              + (f" -> {', '.join(miss_all['gene'])}" if len(miss_all) else
                 "  (every top-1 miss is covered by another output)"))
    thin = w[w["model_top1_margin"] < 0.05]
    print(f"[evidence] top-1 margin over the runner-up: median {w['model_top1_margin'].median():.3f}; "
          f"{len(thin)} receptor(s) below 0.05"
          + (f" -> {', '.join(thin['gene'])} (top-1 is a coin flip there, do not read it as a claim)"
             if len(thin) else ""))
    # A disagreement with a ligand-stimulated measurement weighs more than one with a
    # constitutive-activity reading, so rank them rather than reporting a bare count.
    dis = w[w["model_vs_assays"] == "disagree"]
    if len(dis):
        strong = dis[dis["assay_n_ligand_stimulated"] > 0]
        print(f"[evidence] of {len(dis)} model/assay disagreements, {len(strong)} involve a "
              f"LIGAND-STIMULATED measurement"
              + (f": {', '.join(strong['gene'])}" if len(strong) else "")
              + f"; the rest rest on constitutive activity only"
              + (f": {', '.join(dis[dis['assay_n_ligand_stimulated'] == 0]['gene'])}"
                 if len(dis) > len(strong) else ""))

    md = ["# Per-receptor evidence", "",
          "Three independent sources, kept separate. `n/a` means that source says nothing about the "
          "receptor - GtoPdb leaves many orphans unannotated, and most have never been assayed.", ""]
    print(f"\n{'=' * 78}")
    # The markdown file is the complete dossier and is written from EVERY receptor; --receptor and
    # --disagreements filter the console view only. (They used to filter the file too, so a
    # --receptor run overwrote the supplement with a single block.)
    shown = set(sel["entry_name"])
    for _, r in w.iterrows():
        block = [f"## {r['gene']}  ({r['entry_name']}, {r['uniprot_id']})", "",
                 f"- **model**: {r['model_prediction']}  (tier {r['model_tier']}, confidence "
                 f"{r['model_confidence']}, conformal set {{{r['model_conformal_set']}}}, "
                 f"family flags {r['model_family_flags'] or 'none'})",
                 f"- **structure**: "
                 + (f"{r['structure_observed']} OBSERVED in a complex - {r['structure_pdb']}"
                    if r["structure_observed"] else "no G protein complex structure")
                 + ("   (one engineered complex per structure: 'can bind', not 'only binds')"
                    if r["structure_observed"] else ""),
                 f"- **GtoPdb**: primary {r['gtopdb_primary'] or 'not annotated'}"
                 + (f", secondary {r['gtopdb_secondary']}" if r["gtopdb_secondary"] else "")
                 + (f"  <{r['gtopdb_url']}>" if r["gtopdb_url"] else ""),
                 f"- **assays**: "
                 + ("never assayed" if r["assay_status"] == "never_assayed" else
                    (r["assay_detected"] if r["assay_status"] == "detected"
                     else "assayed, nothing detected (NOT evidence against any family)"))
                 + (f"  ({r['assay_n_measurements']} measurement(s), {r['assay_n_labs']} lab(s), "
                    f"{r['assay_n_ligand_stimulated']} ligand-stimulated)"
                    if r["assay_n_measurements"] else "")]
        mine = l[l["entry_name"] == r["entry_name"]]
        for _, m in mine.iterrows():
            tag = " **[constitutive activity, no ligand]**" if m["constitutive_activity_assay"] else ""
            lig = f", ligand {m['ligand_class']}" if m["ligand_class"] else ""
            block.append(f"    - {m['assay']}: {m['detected']}{lig} - doi:{m['doi'] or 'none given'}{tag}")
        thin = (" **top-1 is a coin flip here - do not read it as a claim**"
                if r["model_top1_margin"] < 0.05 else "")
        block += ["", f"- top-1 margin over the runner-up: {r['model_top1_margin']}{thin}",
                  f"- vs GtoPdb: top-1 **{r['model_vs_gtopdb']}**",
                  f"- vs assays: top-1 **{r['top1_vs_assays']}**, "
                  f"conformal set **{r['conformal_vs_assays']}**, "
                  f"family flags **{r['flags_vs_assays']}**"
                  + ("   (top-1 misses where another output does not)"
                     if r["top1_vs_assays"] == "disagree"
                     and "agree" in (r["conformal_vs_assays"], r["flags_vs_assays"]) else ""),
                  f"- GtoPdb vs assays: **{r['gtopdb_vs_assays']}**", ""]
        md += block
        if r["entry_name"] in shown and (a.receptor or a.disagreements or len(sel) <= 12):
            print("\n".join(block))
    (OUTPUT_DIR / "evidence_table.md").write_text("\n".join(md), encoding="utf-8")
    if not (a.receptor or a.disagreements or len(sel) <= 12):
        print(f"(per-receptor blocks written to the markdown file; use --receptor or "
              f"--disagreements to print them here)")
    print(f"{'=' * 78}")
    print(f"-> {OUTPUT_DIR / 'evidence_table.csv'}")
    print(f"-> {OUTPUT_DIR / 'evidence_sources.csv'}  (one row per assay, with DOI)")
    print(f"-> {OUTPUT_DIR / 'evidence_table.md'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--receptor", default="", help="gene symbol or entry_name, e.g. GPR75")
    p.add_argument("--disagreements", action="store_true", help="only rows where sources disagree")
    p.add_argument("--xlsx", default="", help=f"GtoPdb coupling xlsx (default: {DEFAULT_XLSX})")
    main(p.parse_args())
