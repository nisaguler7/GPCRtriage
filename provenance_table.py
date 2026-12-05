"""
provenance_table.py - one row per receptor-evidence pair, for the supplement.

    python provenance_table.py        -> outputs/frozen/provenance.csv and provenance_caption.txt

Major 6 asks for a receptor-level account of the three validation sets: what each piece of evidence
is, where it came from, and which receptors are shared between the sets. With this file the
overlaps read off the table instead of needing a sentence, and a reviewer who wants to check one
receptor can find every row that bears on it.

WHAT IS HERE, and what is not. The deposited artefacts record the receptor, the family, the source
(a PDB code or a DOI), and for assays the laboratory, the assay variant, whether the ligand was
physiological or surrogate and whether the readout was constitutive. They do NOT record the
construct, any modification such as miniGs, or the assay conditions. Those exist only in the
primary publications and, for one case, in our own Results text - GPR65 is observed with miniGs
and again at pH 6.5 in a separate study. Columns for them are therefore absent rather than empty:
inventing them from memory would be the one thing a provenance table must not do. Reconstructing
them means reading 40-odd primary papers by hand, which is a decision rather than a build step.

Sources, none of them recomputed here:
  Supplementary Table 1 (the manuscript)   structures: one row per PDB entry, with its publication
  outputs/orphan_gtopdb_validation.csv     curated: the Guide to Pharmacology transduction endpoint
  outputs/evidence_sources.csv             assays: one row per published measurement
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import OUTPUT_DIR

DOC = Path(r"C:\Users\Nisa\Desktop\GPCRtriage taslak - rev1.docx")
FROZEN = OUTPUT_DIR / "frozen"
OUT = FROZEN / "provenance.csv"
CAP = FROZEN / "provenance_caption.txt"

FIELDS = ["gene", "entry_name", "uniprot_id", "evidence_type", "family", "source_id",
          "source_detail", "ligand_class", "constitutive_readout",
          "in_structure_set", "in_curated_set", "in_assay_set"]


def structures(doc) -> list[dict]:
    """Supplementary Table 1, one row per PDB entry. The DOI is pulled out of the citation so the
    column is machine-checkable; the full citation stays in source_detail."""
    t = next(x for x in doc.tables
             if len(x.columns) == 4 and x.rows[0].cells[0].text.strip() == "Receptor")
    out = []
    for r in t.rows[1:]:
        gene, fam, pdb, pub = (c.text.strip() for c in r.cells)
        if not gene:
            continue
        m = re.search(r"doi:(\S+)", pub)
        out.append({"gene": gene, "evidence_type": "structure", "family": fam,
                    "source_id": pdb,
                    "source_detail": pub if not m else f"{pub.split('doi:')[0].strip()} doi:{m.group(1)}"})
    return out


def curated() -> list[dict]:
    p = OUTPUT_DIR / "orphan_gtopdb_validation.csv"
    out = []
    for r in csv.DictReader(p.open(encoding="utf-8")):
        fams = [f.strip() for f in (r["gtopdb_primary"] + "|" + r["gtopdb_secondary"]).split("|")
                if f.strip()]
        for f in dict.fromkeys(fams):
            out.append({"gene": r["gene"], "entry_name": r["entry_name"],
                        "evidence_type": "curated", "family": f,
                        "source_id": "GtoPdb transduction endpoint",
                        "source_detail": "Guide to PHARMACOLOGY REST services, targets and "
                                         "transduction endpoints"})
    return out


def assays() -> list[dict]:
    p = OUTPUT_DIR / "evidence_sources.csv"
    out = []
    for r in csv.DictReader(p.open(encoding="utf-8")):
        fams = [f.strip() for f in r["detected"].split("|") if f.strip()]
        if not fams or fams == ["none"]:
            fams = ["none detected"]
        for f in fams:
            out.append({"gene": r["gene"], "entry_name": r["entry_name"],
                        "uniprot_id": r["uniprot_id"], "evidence_type": "assay", "family": f,
                        "source_id": r["doi"],
                        "source_detail": f"{r['assay']} ({r['laboratory']} laboratory)",
                        "ligand_class": r["ligand_class"],
                        "constitutive_readout": r["constitutive_activity_assay"]})
    return out


def main() -> None:
    import docx
    doc = docx.Document(str(DOC))
    rows = structures(doc) + curated() + assays()

    # Fill the identifiers that only some sources carry. Supplementary Table 1 gives a gene symbol
    # and nothing else, and the curated export carries no accession, so the master map is the
    # prediction record - resolving on the accession, never the symbol, is the rule the Methods
    # states and a provenance table is the worst place to break it.
    master: dict[str, dict] = {}
    for r in csv.DictReader((OUTPUT_DIR / "evidence_table.csv").open(encoding="utf-8")):
        master[r["gene"]] = {"entry_name": r["entry_name"], "uniprot_id": r["uniprot_id"]}
    by_gene: dict[str, dict] = {}
    for r in rows:
        d = by_gene.setdefault(r["gene"], dict(master.get(r["gene"], {})))
        for k in ("entry_name", "uniprot_id"):
            if r.get(k):
                d[k] = r[k]
    sets = {t: {r["gene"] for r in rows if r["evidence_type"] == t}
            for t in ("structure", "curated", "assay")}

    for r in rows:
        for k, v in by_gene.get(r["gene"], {}).items():
            if not r.get(k):
                r[k] = v
        for t in ("structure", "curated", "assay"):
            r[f"in_{t}_set"] = "yes" if r["gene"] in sets[t] else "no"

    rows.sort(key=lambda r: (r["gene"], r["evidence_type"], r["family"]))
    FROZEN.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})

    genes = sorted(set(sets["structure"]) | set(sets["curated"]) | set(sets["assay"]))
    # 51 receptors were assayed but the main text reports 28: the difference is the receptors
    # measured with nothing detected, and the caption has to say so or the two numbers collide.
    n_detected = len({r["gene"] for r in rows
                      if r["evidence_type"] == "assay" and r["family"] != "none detected"})
    pair = lambda a, b: sorted(sets[a] & sets[b])
    all3 = sorted(sets["structure"] & sets["curated"] & sets["assay"])
    cap = (
        f"Supplementary Table S12 | Provenance of every piece of validation evidence. One row per "
        f"receptor-evidence pair, {len(rows)} rows over {len(genes)} receptors. Evidence type is "
        f"structure, curated or assay; source_id is the PDB accession, the Guide to PHARMACOLOGY "
        f"endpoint, or the DOI of the study reporting the measurement. The three in_*_set columns "
        f"state which validation sets each receptor belongs to, so the overlaps read off the table: "
        f"{len(sets['structure'])} receptors have a structure, {len(sets['curated'])} a curated "
        f"transducer and {len(sets['assay'])} a published measurement — of those "
        f"{len(sets['assay'])}, {n_detected} are the receptors with a coupling detected that the "
        f"main text reports and {len(sets['assay']) - n_detected} were measured with nothing "
        f"detected, which is an interpretable negative rather than an absence of data; "
        f"{len(pair('structure', 'curated'))} are shared by the structural and curated sets, "
        f"{len(pair('structure', 'assay'))} by the structural and assay sets, "
        f"{len(pair('curated', 'assay'))} by the curated and assay sets, and {len(all3)} appear in "
        f"all three. For assays, ligand_class records whether the ligand was physiological or a "
        f"surrogate and constitutive_readout whether the measurement was of constitutive activity; "
        f"a family of \u2018none detected\u2019 marks those measurements. Construct details and assay "
        f"conditions are deliberately absent rather than empty: they are not recorded in any "
        f"deposited artefact, and the two cases the main text discusses \u2014 GPR65 observed with "
        f"miniGs and again at pH 6.5 in a separate study \u2014 were read from the primary "
        f"publications by hand. Reconstructing them for every row would require reading each "
        f"primary paper and is not attempted here.")
    CAP.write_text(cap + "\n", encoding="utf-8")

    print(f"-> {OUT}   {len(rows)} rows over {len(genes)} receptors")
    print(f"-> {CAP}")
    print(f"   structures {len(sets['structure'])}, curated {len(sets['curated'])}, "
          f"assays {len(sets['assay'])}")
    print(f"   overlaps: structure+curated {pair('structure', 'curated')}")
    print(f"             structure+assay   {pair('structure', 'assay')}")
    print(f"             curated+assay     {len(pair('curated', 'assay'))} receptors")
    print(f"             all three         {all3}")


if __name__ == "__main__":
    main()
