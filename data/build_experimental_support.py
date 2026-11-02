"""
data/build_experimental_support.py
Turns the experimental assays (data/experimental_coupling.csv) into a SEPARATE evidence tier for the
labelled receptors: a G protein family counts as "experimentally supported" when it was detected by at
least MIN_LABS independent laboratories (Bouvier, Inoue, Lambert, Martemyanov, Roth).

    python -m data.build_experimental_support

Output data/experimental_support_labels.csv, one row per (labelled receptor, family):
    entry_name, uniprot_id, gene_symbol, g_family, n_labs, labs, assays, dois, evidence_level,
    in_gtopdb_primary, in_gtopdb_secondary, warning

IMPORTANT (also stated in the paper)
  * This tier is NOT part of the curated GtoPdb primary/secondary labels. It is used only by the multi-label
    family heads (models/multilabel.py); the single-label models and all "primary" metrics stay GtoPdb-only.
  * Every row whose family is not already curated in GtoPdb carries a warning text.
  * Absence of detection is never a negative label.
"""
from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR, GPROTEIN_CLASSES
from data.label_store import VERIFIED_PATH, _split

EXP_PATH = DATA_DIR / "experimental_coupling.csv"
SUPPORT_PATH = DATA_DIR / "experimental_support_labels.csv"
MIN_LABS = 2


def lab_of(assay: str) -> str:
    return assay.split("-")[0]          # Bouvier-GEMTA -> Bouvier, Lambert-RGB-GDP_Econst -> Lambert, ...


def build(min_labs: int = MIN_LABS) -> pd.DataFrame:
    exp = pd.read_csv(EXP_PATH)
    lab = pd.read_csv(VERIFIED_PATH, dtype=str).fillna("")
    exp = exp[~exp["is_orphan"] & exp["uniprot_id"].isin(lab["uniprot_id"])].copy()
    exp["lab"] = exp["assay"].map(lab_of)
    info = lab.set_index("uniprot_id")
    rows = []
    for c in GPROTEIN_CLASSES:
        d = exp[exp[c] == 1]
        for acc, g in d.groupby("uniprot_id"):
            labs = sorted(g["lab"].unique())
            if len(labs) < min_labs:
                continue
            r = info.loc[acc]
            prim, sec = c in _split(r["primary"]), c in _split(r["secondary"])
            rows.append({
                "entry_name": r["entry_name"], "uniprot_id": acc, "gene_symbol": r["gene_symbol"],
                "g_family": c, "n_labs": len(labs), "labs": "|".join(labs),
                "assays": "|".join(sorted(g["assay"].unique())), "dois": "|".join(sorted(set(g["doi"]))),
                "evidence_level": f"experimental, >= {min_labs} independent laboratories",
                "in_gtopdb_primary": prim, "in_gtopdb_secondary": sec,
                "warning": "" if (prim or sec) else
                           f"NOT curated as {c} coupling in GtoPdb; detected by {len(labs)} independent labs "
                           f"({', '.join(labs)}) - experimental evidence only"})
    return pd.DataFrame(rows)


def load_matrix(lab_rows: pd.DataFrame) -> "np.ndarray":
    """(n_lab, C) 0/1 matrix aligned to `lab_rows` (needs column uniprot_id); zeros if the file is absent."""
    import numpy as np
    Y = np.zeros((len(lab_rows), len(GPROTEIN_CLASSES)), np.float32)
    if not SUPPORT_PATH.exists():
        return Y
    s = pd.read_csv(SUPPORT_PATH)
    pos = {u: i for i, u in enumerate(lab_rows["uniprot_id"].tolist())}
    for _, r in s.iterrows():
        if r["uniprot_id"] in pos:
            Y[pos[r["uniprot_id"]], GPROTEIN_CLASSES.index(r["g_family"])] = 1.0
    return Y


def main():
    df = build()
    df.to_csv(SUPPORT_PATH, index=False)
    new = df[df["warning"] != ""]
    print(f"[support] {len(df)} (receptor, family) pairs supported by >= {MIN_LABS} independent labs; "
          f"{len(new)} are NOT curated in GtoPdb (they carry a warning)")
    print(new.groupby("g_family").size().to_string())
    print(f"-> {SUPPORT_PATH}")


if __name__ == "__main__":
    main()
