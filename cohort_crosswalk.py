"""
cohort_crosswalk.py - one row per receptor, and the rule that put it where it is.

    python cohort_crosswalk.py        -> outputs/frozen/crosswalk.csv and crosswalk_caption.txt

Major 3's first half. The manuscript says 184 receptors "possess a curated primary or secondary
transducer, while 76 lack such annotation and constitute the prediction set", and separately that
30 orphans carry a curated transducer. Both are true of the artefacts and they look like a
contradiction, because the first sentence names the wrong rule. This file states the real one and
lets a reviewer reconstruct the cohort from a single table.

THE RULE, read out of data/import_gproteindb_xlsx.py rather than paraphrased:

  1. start from the Class A rows of the GtoPdb tab of GPCRdb's coupling workbook (286 rows);
  2. exclude every receptor that is in the 76-receptor IUPHAR orphan list OR whose `Family` cell
     contains "orphan" - 83 rows, and this is the step the manuscript mis-describes. Exclusion is
     by ORPHAN STATUS, which is the absence of a known endogenous ligand, NOT by the absence of a
     coupling annotation: 30 of those 83 do carry a curated primary coupling, which is exactly
     what makes them a held-out set;
  3. of the 203 that remain, a receptor joins the labelled set if it has at least one PRIMARY
     entry (code 1) over the four Ga families - 184. The other 19 are dropped for having only
     secondary entries or none;
  4. GPR79 is excluded from the prediction side as an IUPHAR pseudogene, leaving 75 predictable
     orphans of the 76.

The four coupling columns are numeric: 1 = primary, 2 = secondary, 0 = not annotated. They are
never blank, so a presence test on emptiness matches every row and silently reports that every
receptor is annotated - which is how the count was got wrong the first time it was checked here.

Receptors are resolved on the UNIPROT ACCESSION throughout. The workbook carries both `UniProt`
(UniProt's mnemonic) and `Uniprot` (the accession), and our entry names follow GPCRdb; the two
naming systems disagree for 13 of these receptors, so matching on a name loses them.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import GPROTEIN_CLASSES, OUTPUT_DIR, PSEUDOGENES, RAW_DIR

XLSX = RAW_DIR / "GPCR-G_protein_couplings.xlsx"
FROZEN = OUTPUT_DIR / "frozen"
OUT = FROZEN / "crosswalk.csv"
CAP = FROZEN / "crosswalk_caption.txt"
WORKBOOK_SNAPSHOT = "2026-10-14"        # the `retrieved` column of data/verified_coupling_labels.csv
ORPHAN_RESOLVED = "2026-10-16"          # mtime of data/orphan_list_resolved.csv; see the caption

FIELDS = ["uniprot", "entry_name", "gene", "gtopdb_name", "cohort", "orphan",
          "workbook_primary", "workbook_secondary", "workbook_snapshot", "orphan_list_resolved",
          "assignment_reason", "in_validation"]

# A closed vocabulary, not free text: the reason a reviewer most often wants is the one that makes
# a receptor look misfiled, and it has to be the same string every time.
REASONS = {
    "labelled": "workbook primary entry present and not an orphan",
    "prediction_orphan": "IUPHAR orphan: excluded from training regardless of annotation",
    "excluded_file_orphan_only": "in the workbook's orphan family but not in the IUPHAR orphan "
                                 "list: neither trained on nor predicted",
    "prediction_no_primary": "no primary entry over the four Ga families",
    "excluded_pseudogene": "IUPHAR pseudogene; encodes no receptor protein",
}


def main() -> None:
    from data.data_fetcher import load_orphan_list
    g = pd.read_excel(XLSX, sheet_name="GtoPdb")
    g.columns = [str(c).replace("\n", " ") for c in g.columns]
    a = g[g["Class"].astype(str).str.startswith("A")]

    orphans = load_orphan_list()
    name_of_acc = {o["accession"]: o["entry_name"] for o in orphans if o["accession"]}
    orphan_acc = set(name_of_acc)

    labelled = {r["uniprot_id"] for r in csv.DictReader(
        (Path(__file__).parent / "data" / "verified_coupling_labels.csv").open(encoding="utf-8"))}
    predicted = {r["uniprot_id"] for r in csv.DictReader((FROZEN / "predictions.csv").open(encoding="utf-8"))}
    prov = list(csv.DictReader((FROZEN / "provenance.csv").open(encoding="utf-8")))
    val = {}
    for r in prov:
        val.setdefault(r["uniprot_id"], set()).add(r["evidence_type"])

    rows = []
    for _, r in a.iterrows():
        acc = str(r["Uniprot"]).strip()
        prim = [c for c in GPROTEIN_CLASSES if r[f"1'-2' {c}"] == 1]
        sec = [c for c in GPROTEIN_CLASSES if r[f"1'-2' {c}"] == 2]
        is_orphan = acc in orphan_acc or "orphan" in str(r.get("Family", "")).lower()
        name = name_of_acc.get(acc, f"{str(r['UniProt']).lower()}_human")
        if name in PSEUDOGENES:
            cohort, reason = "excluded", "excluded_pseudogene"
        elif acc in orphan_acc:
            cohort, reason = "prediction", "prediction_orphan"
        elif is_orphan:
            # the workbook calls it an orphan and our list does not, so the importer drops it from
            # training while predict_orphans.py never sees it: it belongs to neither cohort, and
            # saying so is the whole point of this table
            cohort, reason = "excluded", "excluded_file_orphan_only"
        elif prim:
            cohort, reason = "labelled", "labelled"
        else:
            cohort, reason = "excluded", "prediction_no_primary"
        rows.append({
            "uniprot": acc, "entry_name": name, "gene": str(r.get("Gene", "")),
            "gtopdb_name": str(r.get("UniProt", "")), "cohort": cohort,
            "orphan": "yes" if is_orphan else "no",
            "workbook_primary": "|".join(prim), "workbook_secondary": "|".join(sec),
            "workbook_snapshot": WORKBOOK_SNAPSHOT, "orphan_list_resolved": ORPHAN_RESOLVED,
            "assignment_reason": reason,
            "in_validation": "|".join(sorted(val.get(acc, ()))),
        })

    # receptors our pipeline knows about that are not Class A rows in the workbook at all -
    # GPR79 among them, which is why it was missing from the first build of this table
    seen = {r["uniprot"] for r in rows}
    extra = list(orphans) + [{"entry_name": n, "accession": "", "name": ""} for n in PSEUDOGENES
                             if n not in {o["entry_name"] for o in orphans}]
    for o in extra:
        if o["accession"] not in seen:
            name = o["entry_name"]
            rows.append({
                "uniprot": o["accession"] or "(not in the workbook)",
                "entry_name": name, "gene": o.get("name", ""),
                "gtopdb_name": "", "cohort": "excluded" if name in PSEUDOGENES else "prediction",
                "orphan": "yes", "workbook_primary": "", "workbook_secondary": "",
                "workbook_snapshot": WORKBOOK_SNAPSHOT, "orphan_list_resolved": ORPHAN_RESOLVED,
                "assignment_reason": "excluded_pseudogene" if name in PSEUDOGENES
                                     else "prediction_orphan",
                "in_validation": "|".join(sorted(val.get(o["accession"], ()))),
            })

    rows.sort(key=lambda r: (r["cohort"], r["gene"] or r["entry_name"]))
    FROZEN.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    n = {k: sum(1 for r in rows if r["cohort"] == k) for k in ("labelled", "prediction", "excluded")}
    annotated_orphans = sum(1 for r in rows
                            if r["cohort"] == "prediction" and r["workbook_primary"])
    cap = (
        f"Supplementary Table S14 | Receptor crosswalk and cohort assignment. One row per receptor, "
        f"{len(rows)} rows. Cohort assignment is decided by the frozen GtoPdb tab of GPCRdb's "
        f"coupling workbook, snapshot {WORKBOOK_SNAPSHOT}, together with the IUPHAR orphan list "
        f"resolved {ORPHAN_RESOLVED}. A Class A receptor is excluded from training if it is an "
        f"IUPHAR orphan or sits in the workbook's own orphan family, whatever its annotation; of "
        f"the receptors so excluded, {annotated_orphans} carry a curated primary coupling, and "
        f"that is what makes them held-out evidence rather than missing data. Of the receptors "
        f"that remain, one joins the labelled set if it has at least one primary entry over the "
        f"four Ga families, giving {n['labelled']}; the rest are recorded with the reason "
        f"‘{REASONS['prediction_no_primary']}’. The coupling columns are numeric — "
        f"1 primary, 2 secondary, 0 not annotated — and are never blank, so an emptiness test "
        f"on them reports every receptor as annotated. assignment_reason is a closed vocabulary: "
        + "; ".join(f"‘{k}’ ({v})" for k, v in REASONS.items()) +
        ". Receptors are resolved on the UniProt accession, never on a symbol or mnemonic: the "
        f"workbook's name column carries UniProt's mnemonic while entry names here follow GPCRdb, "
        f"and the two disagree for 13 receptors. gtopdb_name reports the workbook's own name so a "
        f"reader matching this table against theirs can see why a name differs. in_validation "
        f"lists which of the three validation sets the receptor falls in, cross-referenced to "
        f"Supplementary Table S12. GPR79 appears with its exclusion reason.")
    CAP.write_text(cap + "\n", encoding="utf-8")

    print(f"-> {OUT}   {len(rows)} rows")
    print(f"-> {CAP}")
    print(f"   labelled {n['labelled']}, prediction {n['prediction']}, excluded {n['excluded']}")
    print(f"   orphans in the prediction set carrying a workbook primary: {annotated_orphans}")
    print(f"   cohort agrees with data/verified_coupling_labels.csv: "
          f"{ {r['uniprot'] for r in rows if r['cohort'] == 'labelled'} == labelled }")
    print(f"   cohort agrees with outputs/frozen/predictions.csv: "
          f"{ {r['uniprot'] for r in rows if r['cohort'] == 'prediction'} >= predicted }")


if __name__ == "__main__":
    main()
