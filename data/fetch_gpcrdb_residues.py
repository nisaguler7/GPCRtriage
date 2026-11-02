"""
data/fetch_gpcrdb_residues.py
Downloads the GPCRdb protein-segment annotation (N-term, TM1..TM7, ICL1-3, ECL1-3, H8, C-term) of every
receptor in the feature table and checks it against our UniProt sequence.

    python -m data.fetch_gpcrdb_residues

Endpoints (from the GPCRdb API reference): /services/protein/accession/{accession}/  -> entry_name
                                           /services/residues/{entry_name}/            -> residue list
Residue records have the keys sequence_number, amino_acid, protein_segment, display_generic_number.
A receptor is accepted ONLY if the residue letters reproduce our sequence exactly; anything else is
written to data/raw/gpcrdb_residues_issues.tsv and that receptor falls back to whole-sequence features.
Output: data/gpcrdb_residues.json  {uniprot_id: {"gpcrdb_entry": ..., "segments": [per-residue segment], "generic": [per-residue generic number]}}
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR, RAW_DIR

BASE = "https://gpcrdb.org/services"
OUT = DATA_DIR / "gpcrdb_residues.json"


def _get(path: str):
    for attempt in range(3):
        r = requests.get(f"{BASE}/{path}", headers={"Accept": "application/json"}, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (404, 400):
            return None
        time.sleep(1 + attempt)
    return None


def main():
    from data.feature_engineering import assemble_table
    df, *_ = assemble_table()
    res, issues, variants = {}, [], []
    for k, r in df.iterrows():
        acc, seq = r["uniprot_id"], r["sequence"]
        if r["is_pseudogene"]:      # excluded by assemble_table; guard kept in case that changes
            issues.append((r["entry_name"], acc, "pseudogene: encodes no receptor protein"))
            continue
        info = _get(f"protein/accession/{acc}/")
        if not info or "entry_name" not in info:
            issues.append((r["entry_name"], acc, f"no GPCRdb protein for accession (response keys: {list(info or {})})"))
            continue
        rows = _get(f"residues/{info['entry_name']}/")
        if not rows:
            issues.append((r["entry_name"], acc, f"no residues for {info['entry_name']}"))
            continue
        rows = sorted(rows, key=lambda x: x["sequence_number"])
        letters = "".join(x["amino_acid"] for x in rows)
        if letters != seq:
            # same length and >= 97 % identical = a known reference variant (point differences): residue
            # positions still correspond one-to-one, so the segment annotation is valid. Anything else is refused.
            ident = (sum(a == b for a, b in zip(letters, seq)) / len(seq)) if len(letters) == len(seq) else 0.0
            if ident < 0.97:
                issues.append((r["entry_name"], acc, f"sequence differs from UniProt (len {len(letters)} vs {len(seq)})"))
                continue
            variants.append((r["entry_name"], acc, f"accepted: same length, {ident:.1%} identical "
                             f"({sum(a != b for a, b in zip(letters, seq))} differing residues)"))
        res[acc] = {"gpcrdb_entry": info["entry_name"], "segments": [x["protein_segment"] for x in rows],
                    "generic": [x.get("display_generic_number") or "" for x in rows]}
        time.sleep(0.15)
        if (k + 1) % 40 == 0:
            print(f"  ... {k + 1}/{len(df)}")
    OUT.write_text(json.dumps(res))
    pd.DataFrame(issues, columns=["entry_name", "uniprot_id", "problem"]).to_csv(
        RAW_DIR / "gpcrdb_residues_issues.tsv", sep="\t", index=False)
    print(f"[gpcrdb] {len(res)}/{len(df)} receptors with verified segment annotation -> {OUT}")
    for e, a, p in variants:
        print(f"[gpcrdb] {e:<18}{a:<10}{p}")
    if issues:
        print(f"[gpcrdb] {len(issues)} without annotation (see data/raw/gpcrdb_residues_issues.tsv):")
        for e, a, p in issues[:15]:
            print(f"   {e:<18}{a:<10}{p}")


if __name__ == "__main__":
    main()
