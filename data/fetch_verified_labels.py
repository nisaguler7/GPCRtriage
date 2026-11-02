"""
data/fetch_verified_labels.py
Builds data/verified_coupling_labels.csv + data/sequences.csv from primary databases.

RUN THIS ON A MACHINE WITH INTERNET ACCESS:
    python -m data.fetch_verified_labels            # fetch everything
    python -m data.fetch_verified_labels --refresh  # ignore cached raw responses

Design rules (to prevent hallucinated labels)
  * No label is typed in code. Every row comes from a GtoPdb API response and
    carries source + URL + retrieval date. Raw responses are kept in data/raw/.
  * Class A membership + family grouping come from GPCRdb; the 76 orphans come
    from the IUPHAR list in data_fetcher.py and are EXCLUDED from training.
  * Any transduction string we cannot map to Gs / Gi/o / Gq/11 / G12/13 is written
    to data/raw/unmapped_transduction.tsv and the row is skipped (never guessed).
  * Endpoint shapes are validated; if the API changed, the script stops with a
    clear message instead of silently producing an empty/partial dataset.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (DATA_DIR, RAW_DIR, GPCRDB_BASE_URL, GTOPDB_BASE_URL,
                    UNIPROT_BASE_URL, GPROTEIN_CLASSES, PSEUDOGENES)
from data.label_store import VERIFIED_PATH

TODAY = dt.date.today().isoformat()

# Free-text -> class. Order matters (G12/13 and Gq/11 before Gi / Gs).
_PATTERNS = [
    ("G12/13", re.compile(r"G\s*12|G\s*13", re.I)),
    ("Gq/11",  re.compile(r"G\s*q|G\s*11|Gαq", re.I)),
    ("Gi/o",   re.compile(r"G\s*i|G\s*o\b|G\s*i\s*/\s*G\s*o|Gαi|Gαo", re.I)),
    ("Gs",     re.compile(r"G\s*s\b|Gαs|G\s*s\s*family", re.I)),
]


def map_transduction(text: str) -> list[str] | None:
    """Map a GtoPdb transduction string to classes; None if nothing recognised."""
    found = []
    t = text or ""
    for cls, pat in _PATTERNS:
        if pat.search(t):
            found.append(cls)
            t = pat.sub(" ", t)          # avoid 'G12/G13' also matching 'G1'/'Gs' patterns
    return found or None


def get_json(url: str, cache_name: str, params: dict | None = None, refresh=False,
             retries: int = 3):
    cache = RAW_DIR / f"{cache_name}.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    last = None
    for k in range(retries):
        try:
            r = requests.get(url, params=params, timeout=40)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            data = r.json()
            cache.write_text(json.dumps(data))
            return data
        except Exception as e:                      # noqa: BLE001
            last = e
            time.sleep(2 ** k)
    raise RuntimeError(f"GET {url} failed after {retries} tries: {last}")


def fetch_class_a_from_gpcrdb(refresh=False) -> pd.DataFrame:
    """Human Class A receptors with family slugs (used as CV groups)."""
    data = get_json(f"{GPCRDB_BASE_URL}/proteinfamily/proteins/001/", "gpcrdb_class_a", refresh=refresh)
    if not isinstance(data, list) or not data:
        raise RuntimeError("GPCRdb Class A listing is empty/unexpected; check the endpoint "
                           "in a browser and update fetch_class_a_from_gpcrdb().")
    rows = []
    for p in data:
        if "human" not in str(p.get("entry_name", "")).lower():
            continue
        rows.append({"entry_name": p["entry_name"], "uniprot_id": p.get("accession", ""),
                     "name": p.get("name", ""), "family_slug": p.get("family", "")})
    df = pd.DataFrame(rows)
    if len(df) < 200:
        raise RuntimeError(f"Only {len(df)} human Class A receptors from GPCRdb - expected >200.")
    return df


def uniprot_record(acc: str, refresh=False) -> dict | None:
    return get_json(f"{UNIPROT_BASE_URL}/{acc}.json", f"uniprot_{acc}", refresh=refresh)


def gtopdb_target_id(acc: str, refresh=False) -> int | None:
    data = get_json(f"{GTOPDB_BASE_URL}/targets", f"gtopdb_target_{acc}",
                    params={"type": "GPCR", "database": "UniProt", "accession": acc},
                    refresh=refresh)
    if not data:
        return None
    return int(data[0]["targetId"])


def gtopdb_transduction(tid: int, refresh=False) -> list[dict]:
    data = get_json(f"{GTOPDB_BASE_URL}/targets/{tid}/transduction", f"gtopdb_transd_{tid}",
                    refresh=refresh)
    return data or []


# IUPHAR display names that are not HGNC gene symbols. Each alias is still checked against UniProt
# (the hit's gene name must come back), so a wrong alias fails instead of being trusted.
GENE_ALIAS = {"BB3 receptor": "BRS3"}


def resolve_orphans(refresh=False) -> pd.DataFrame:
    """
    Check every hand-typed orphan accession against UniProt (gene name must match) and, where it does not,
    look the accession up BY GENE NAME in reviewed human UniProt. Nothing is guessed: the result and the
    reason for every row are written to data/orphan_list_resolved.csv (status 'ok' or why not).
    """
    from data.data_fetcher import _get_builtin_class_a_list, ORPHAN_RESOLVED
    rows = []
    for r in [x for x in _get_builtin_class_a_list() if x["ligand_type"] == "orphan"]:
        gene, acc = GENE_ALIAS.get(r["name"], r["name"]), r["accession"]
        rec = uniprot_record(acc, refresh)
        genes = {g.get("geneName", {}).get("value", "").upper() for g in (rec or {}).get("genes", [])}
        if rec is not None and gene.upper() in genes:
            rows.append({"entry_name": r["entry_name"], "name": gene, "accession_builtin": acc,
                         "accession_uniprot": acc, "status": "ok"})
            continue
        hit = get_json(f"{UNIPROT_BASE_URL}/search", f"uniprot_search_{gene}", refresh=refresh,
                       params={"query": f"gene_exact:{gene} AND organism_id:9606 AND reviewed:true",
                               "fields": "accession,gene_primary", "format": "json"})
        res = (hit or {}).get("results", [])
        if len(res) == 1:
            rows.append({"entry_name": r["entry_name"], "name": gene, "accession_builtin": acc,
                         "accession_uniprot": res[0]["primaryAccession"],
                         "status": "ok"})
            print(f"  [orphans] {gene}: built-in {acc} does not match; UniProt says {res[0]['primaryAccession']}")
        elif len(res) == 0 and r["entry_name"] in PSEUDOGENES:
            # pseudogene without a reviewed UniProt entry: stays in the list as 'not predictable', no sequence
            rows.append({"entry_name": r["entry_name"], "name": gene, "accession_builtin": acc,
                         "accession_uniprot": "", "status": "ok_pseudogene_no_sequence"})
        else:
            rows.append({"entry_name": r["entry_name"], "name": gene, "accession_builtin": acc,
                         "accession_uniprot": "", "status": f"unresolved ({len(res)} UniProt hits)"})
    df = pd.DataFrame(rows)
    df.to_csv(ORPHAN_RESOLVED, index=False)
    n_fix = int((df["accession_builtin"] != df["accession_uniprot"]).sum())
    print(f"[orphans] {len(df)} orphans checked, {n_fix} accession(s) corrected from UniProt, "
          f"{int((~df['status'].str.startswith('ok')).sum())} unresolved -> {ORPHAN_RESOLVED}")
    return df


def main(refresh=False, orphan_entries: set[str] | None = None):
    res = resolve_orphans(refresh)
    if (~res["status"].str.startswith("ok")).any():
        raise SystemExit("Unresolved orphans - fix these before building features (see orphan_list_resolved.csv)")
    from data.data_fetcher import load_orphan_list
    orphan_list = load_orphan_list()
    orphans = {r["entry_name"] for r in orphan_list}
    orphan_acc = {r["accession"] for r in orphan_list}

    classa = fetch_class_a_from_gpcrdb(refresh)
    cand = classa[~classa["uniprot_id"].isin(orphan_acc)].reset_index(drop=True)
    print(f"[labels] {len(classa)} human Class A in GPCRdb; {len(cand)} non-orphan candidates")

    rows, unmapped, no_target, no_annot = [], [], [], []
    seqs = {}
    for i, r in cand.iterrows():
        acc = r["uniprot_id"]
        rec = uniprot_record(acc, refresh)
        if rec is None:
            no_target.append((acc, "uniprot-missing")); continue
        seqs[acc] = rec["sequence"]["value"]
        genes = rec.get("genes") or [{}]
        gene = genes[0].get("geneName", {}).get("value", r["name"])
        tid = gtopdb_target_id(acc, refresh)
        if tid is None:
            no_target.append((acc, "no GtoPdb target")); continue
        trans = gtopdb_transduction(tid, refresh)
        prim, sec, mapped_any = [], [], False
        for t in trans:
            for key, bucket in (("primaryTransduction", prim), ("secondaryTransduction", sec)):
                val = t.get(key)
                texts = val if isinstance(val, list) else ([val] if val else [])
                for tx in texts:
                    m = map_transduction(str(tx))
                    if m is None:
                        unmapped.append((acc, gene, key, tx))
                    else:
                        bucket.extend(m); mapped_any = True
        prim, sec = sorted(set(prim)), sorted(set(sec) - set(prim))
        if not prim:
            no_annot.append((acc, gene)); continue
        rows.append({"entry_name": r["entry_name"], "uniprot_id": acc, "gene_symbol": gene,
                     "family": "_".join(str(r["family_slug"]).split("_")[:3]),
                     "primary": "|".join(prim), "secondary": "|".join(sec),
                     "source": "GtoPdb",
                     "source_url": f"https://www.guidetopharmacology.org/GRAC/ObjectDisplayForward?objectId={tid}",
                     "retrieved": TODAY})
        if (i + 1) % 25 == 0:
            print(f"  ... {i + 1}/{len(cand)}")
        time.sleep(0.15)

    # orphans: sequences + gene symbols (no labels!) so the pipeline has uniprot/gene ids
    for acc in sorted(a for a in orphan_acc if a):
        rec = uniprot_record(acc, refresh)
        if rec:
            seqs[acc] = rec["sequence"]["value"]

    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("0 labelled receptors: the GtoPdb 'transduction' response shape differs "
                           "from what this script expects. Inspect data/raw/gtopdb_transd_*.json "
                           "and adjust gtopdb_transduction()/the key names.")
    out.to_csv(VERIFIED_PATH, index=False)
    pd.DataFrame({"uniprot_id": list(seqs), "sequence": list(seqs.values())}).to_csv(
        DATA_DIR / "sequences.csv", index=False)
    pd.DataFrame(unmapped, columns=["uniprot_id", "gene", "field", "text"]).to_csv(
        RAW_DIR / "unmapped_transduction.tsv", sep="\t", index=False)
    pd.DataFrame(no_target + [(a, "no primary coupling annotated") for a, _ in no_annot],
                 columns=["uniprot_id", "reason"]).to_csv(RAW_DIR / "skipped_receptors.tsv",
                                                          sep="\t", index=False)

    print(f"\n[labels] wrote {len(out)} verified rows -> {VERIFIED_PATH}")
    cnt = {c: int(out["primary"].str.contains(re.escape(c)).sum()) for c in GPROTEIN_CLASSES}
    print(f"[labels] primary-coupling counts: {cnt}")
    print(f"[labels] skipped: {len(no_target)} no target/UniProt, {len(no_annot)} no primary coupling, "
          f"{len(unmapped)} unmapped transduction strings (see data/raw/)")
    if cnt["G12/13"] < 5:
        print("[labels] WARNING: <5 G12/13 examples - G12/13 predictions will be unreliable; "
              "report them as exploratory.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    main(ap.parse_args().refresh)
