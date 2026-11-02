"""
data/import_gproteindb_xlsx.py
Builds data/verified_coupling_labels.csv from the GtoPdb tab of GPCRdb's open download
'GPCR-G_protein_couplings.xlsx' (GproteinDb; the tab is the Guide to Pharmacology coupling annotation
as exported by GPCRdb), then fetches the UniProt sequences. No GtoPdb API key is needed.

    python -m data.import_gproteindb_xlsx --xlsx data/raw/GPCR-G_protein_couplings.xlsx

Rules (same as fetch_verified_labels.py)
  * labels come ONLY from the file's own columns "1'-2' Gs / Gi/o / Gq/11 / G12/13" (1 = primary, 2 = secondary);
    nothing is typed by hand, "G protein (identity unknown)", yeast GPa1 and "G protein independent" are ignored
  * only Class A ('A (Rhodopsin)') receptors, and never the 76 IUPHAR orphans (their accessions come from
    data/orphan_list_resolved.csv, which is verified against UniProt)
  * the receptor's file accession is cross-checked with UniProt (gene symbol must match) before sequences are used
  * every row carries source, URL (GtoPdb object page from the file's IUPHAR target id) and retrieval date
"""
from __future__ import annotations
import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR, RAW_DIR, GPROTEIN_CLASSES
from data.label_store import VERIFIED_PATH, validate_labels

TODAY = dt.date.today().isoformat()
VIA = "GPCRdb GproteinDb file GPCR-G_protein_couplings.xlsx (GtoPdb tab)"


def build_labels(xlsx: str, orphan_acc: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = pd.read_excel(xlsx, sheet_name="GtoPdb")
    g.columns = [str(c).replace("\n", " ") for c in g.columns]
    need = {"UniProt", "Uniprot", "Gene", "Class", "Family", "IUPHAR TargetID"} | {f"1'-2' {c}" for c in GPROTEIN_CLASSES}
    if not need <= set(g.columns):
        raise SystemExit(f"Unexpected columns; missing {need - set(g.columns)}")
    a = g[g["Class"].astype(str).str.startswith("A")].copy()
    n_class_a = len(a)
    in_orph_family = a["Family"].astype(str).str.contains("orphan", case=False)
    only_file = a[in_orph_family & ~a["Uniprot"].isin(orphan_acc)]
    only_ours = sorted(orphan_acc - set(a["Uniprot"])) if orphan_acc else []
    if len(only_file):
        print(f"[import] NOTE: {len(only_file)} receptors are in the file's orphan family but not in our 76-orphan list "
              f"(excluded from training anyway): {only_file['Gene'].tolist()}")
    if only_ours:
        print(f"[import] NOTE: {len(only_ours)} of our 76 orphans are not Class A rows in the file: {only_ours[:10]}...")
    a = a[~a["Uniprot"].isin(orphan_acc) & ~in_orph_family]
    rows, skipped = [], []
    for _, r in a.iterrows():
        prim = [c for c in GPROTEIN_CLASSES if r[f"1'-2' {c}"] == 1]
        sec = [c for c in GPROTEIN_CLASSES if r[f"1'-2' {c}"] == 2]
        if not prim:
            skipped.append({"uniprot_id": r["Uniprot"], "gene": r["Gene"], "reason": "no primary coupling to the 4 G protein families"})
            continue
        rows.append({"entry_name": f"{str(r['UniProt']).lower()}_human", "uniprot_id": r["Uniprot"],
                     "gene_symbol": r["Gene"], "family": r["Family"], "primary": "|".join(prim),
                     "secondary": "|".join(sec), "source": "GtoPdb",
                     "source_url": f"https://www.guidetopharmacology.org/GRAC/ObjectDisplayForward?objectId={int(r['IUPHAR TargetID'])}",
                     "retrieved": TODAY, "via": VIA})
    print(f"[import] Class A in file: {n_class_a}; after removing IUPHAR orphans: {len(a)}; "
          f"with a primary coupling: {len(rows)}")
    return pd.DataFrame(rows), pd.DataFrame(skipped)


def main(xlsx: str, skip_sequences: bool = False):
    from data.data_fetcher import load_orphan_list
    orphans = load_orphan_list()
    orphan_acc = {o["accession"] for o in orphans if o["accession"]}
    lab, skipped = build_labels(xlsx, orphan_acc)
    lab = validate_labels(lab)
    lab.to_csv(VERIFIED_PATH, index=False)
    skipped.to_csv(RAW_DIR / "skipped_receptors.tsv", sep="\t", index=False)
    cnt = {c: int(lab["primary"].str.contains(c, regex=False).sum()) for c in GPROTEIN_CLASSES}
    multi = int(lab["primary"].str.contains(r"\|").sum())
    print(f"[import] wrote {len(lab)} verified rows -> {VERIFIED_PATH}")
    print(f"[import] primary-coupling counts: {cnt}  (receptors with >1 primary class: {multi})")
    if cnt["G12/13"] < 5:
        print("[import] WARNING: <5 G12/13 examples - treat G12/13 predictions as exploratory")
    if skip_sequences:
        return
    # sequences for labelled + orphan receptors, cross-checked against UniProt gene names
    from data.fetch_verified_labels import uniprot_record
    seqs, bad = {}, []
    todo = list(lab[["uniprot_id", "gene_symbol"]].itertuples(index=False)) + \
           [(o["accession"], o["name"]) for o in orphans if o["accession"]]
    for i, (acc, gene) in enumerate(todo):
        rec = uniprot_record(acc)
        if rec is None:
            bad.append((acc, gene, "UniProt record missing")); continue
        genes = {x.get("geneName", {}).get("value", "").upper() for x in rec.get("genes", [])}
        if gene.upper() not in genes and gene.upper() not in {s.upper() for x in rec.get("genes", [])
                                                              for s in [y.get("value", "") for y in x.get("synonyms", [])]}:
            bad.append((acc, gene, f"UniProt gene(s) {sorted(genes)}"))
        seqs[acc] = rec["sequence"]["value"]
        if (i + 1) % 50 == 0:
            print(f"  ... sequences {i + 1}/{len(todo)}")
    pd.DataFrame({"uniprot_id": list(seqs), "sequence": list(seqs.values())}).to_csv(DATA_DIR / "sequences.csv", index=False)
    pd.DataFrame(bad, columns=["uniprot_id", "gene_in_file", "problem"]).to_csv(RAW_DIR / "accession_gene_mismatch.tsv", sep="\t", index=False)
    print(f"[import] {len(seqs)} sequences written; {len(bad)} accession/gene mismatches (see data/raw/accession_gene_mismatch.tsv)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--skip-sequences", action="store_true")
    a = ap.parse_args()
    main(a.xlsx, a.skip_sequences)
