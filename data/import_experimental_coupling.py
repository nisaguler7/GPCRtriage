"""
data/import_experimental_coupling.py
Imports the EXPERIMENTAL G protein-coupling assays that ship in GPCRdb's open file
'GPCR-G_protein_couplings.xlsx' (GproteinDb) into one long table with full provenance:

    python -m data.import_experimental_coupling --xlsx data/raw/GPCR-G_protein_couplings.xlsx

Assays (sheet -> original publication DOI is kept per row, from the file's DOI column):
    Bouvier-GEMTA, Inoue-NanoBiT-G, Inoue-TGFa, Lambert-RGB-GDP_Efficacy, Lambert-RGB-GDP_Econst,
    Martemyanov-FreeGβγ-Nluc, Roth-TRUPATH
Per row the file gives "Supp Gs/Gi/o/Gq/11/G12/13 fam" (1 = the assay detected activation of that family),
and the assay's primary family. Nothing is typed by hand; receptor names are mapped to UniProt accessions
with the file's own RecNamesAll sheet.

Output: data/experimental_coupling.csv (one row per assay x receptor x ligand) with columns
    assay, receptor_name, uniprot_id, is_orphan, doi, ligand_id_type, ligand_id, phys_surr,
    Gs, Gi/o, Gq/11, G12/13 (0/1), primary_family, source, via, retrieved

How it is used
  * evaluate_external.py : independent check of the orphan predictions (orphans are never trained on)
  * (optional, after review) additional labels for labelled receptors - not done automatically.
Absence of a detected family in one assay is NOT evidence of non-coupling.
"""
from __future__ import annotations
import argparse
import datetime as dt
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR, GPROTEIN_CLASSES

OUT = DATA_DIR / "experimental_coupling.csv"
ASSAYS = ["Bouvier-GEMTA", "Inoue-NanoBiT-G", "Inoue-TGFa", "Lambert-RGB-GDP_Efficacy",
          "Lambert-RGB-GDP_Econst", "Martemyanov-FreeGβγ-Nluc", "Roth-TRUPATH"]
TODAY = dt.date.today().isoformat()


def _clean(cols):
    return [re.sub(r"\s+", " ", str(c)).strip() for c in cols]


def build(xlsx: str, orphan_acc: set[str], assays: list[str]) -> pd.DataFrame:
    rn = pd.read_excel(xlsx, sheet_name="RecNamesAll")
    rn.columns = _clean(rn.columns)
    short2acc = dict(zip(rn["UniProt"].astype(str).str.strip(), rn["Accession"].astype(str).str.strip()))
    rows, unmapped = [], set()
    for sheet in assays:
        d = pd.read_excel(xlsx, sheet_name=sheet)
        d.columns = _clean(d.columns)
        need = [f"Supp {c} fam" for c in GPROTEIN_CLASSES]
        if not set(need) <= set(d.columns):
            raise SystemExit(f"{sheet}: columns {need} not found (got {list(d.columns)[:12]})")
        rec_col = d.columns[0]
        for _, r in d.iterrows():
            name = str(r[rec_col]).strip()
            if not name or name == "nan":
                continue
            acc = short2acc.get(name)
            if not acc:
                unmapped.add(f"{sheet}:{name}")
                continue
            supp = {c: int(r[f"Supp {c} fam"] == 1) for c in GPROTEIN_CLASSES}
            prim = str(r.get("Primary (1') fam", "")).strip()
            rows.append({
                "assay": sheet, "receptor_name": name, "uniprot_id": acc, "is_orphan": acc in orphan_acc,
                "doi": str(r.get("DOI", "")), "ligand_id_type": str(r.get("Ligand ID type", "")),
                "ligand_id": str(r.get("Ligand ID", "")), "phys_surr": str(r.get("Phys/ Surr", "")),
                **supp, "primary_family": prim if prim in GPROTEIN_CLASSES else "",
                "source": "GproteinDb/" + sheet,
                "via": "GPCRdb GproteinDb file GPCR-G_protein_couplings.xlsx", "retrieved": TODAY})
    if unmapped:
        print(f"[exp] {len(unmapped)} assay receptors without UniProt mapping (skipped): {sorted(unmapped)[:12]}")
    return pd.DataFrame(rows)


def main(xlsx: str, assays: list[str]):
    from data.data_fetcher import load_orphan_list
    orphan_acc = {o["accession"] for o in load_orphan_list() if o["accession"]}
    df = build(xlsx, orphan_acc, assays)
    df.to_csv(OUT, index=False)
    print(f"[exp] wrote {len(df)} rows -> {OUT}")
    for a, g in df.groupby("assay"):
        print(f"   {a:<28} receptors={g['uniprot_id'].nunique():>3}  of which orphans={g[g.is_orphan]['uniprot_id'].nunique():>3}")
    o = df[df.is_orphan]
    print(f"[exp] orphans with any experimental data: {o['uniprot_id'].nunique()} / {len(orphan_acc)}")
    print("[exp] G12/13 detected (receptor-assay rows):",
          int(df['G12/13'].sum()), "| distinct receptors:", df[df['G12/13'] == 1]['uniprot_id'].nunique())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--assays", nargs="*", default=ASSAYS)
    a = ap.parse_args()
    main(a.xlsx, a.assays)
