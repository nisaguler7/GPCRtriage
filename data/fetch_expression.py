"""
data/fetch_expression.py
Builds tissue-expression matrices (gene x tissue) used by the expression-similarity axis.

RUN ON A MACHINE WITH INTERNET ACCESS:
    python -m data.fetch_expression                 # Human Protein Atlas consensus RNA (bulk file)
    python -m data.fetch_expression --bgee path.tsv # optional: add a Bgee matrix you downloaded
    python -m data.fetch_expression --gxa path.tsv  # optional: add an EBI Expression Atlas matrix

Each resource is kept as its OWN matrix (data/expression_<resource>.csv, columns: gene, tissue, value)
because tissue ontologies differ between resources; similarity is computed per resource and then
averaged (expression_similarity.py). Nothing is imputed: a gene absent from a resource is simply
absent from that resource's similarity.

Input schema for --bgee/--gxa: a tab/CSV file with columns  gene_symbol, tissue, value
(convert the downloaded Bgee/Expression Atlas table to this layout first; the script validates it).
"""
from __future__ import annotations
import argparse
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR, RAW_DIR, HPA_DOWNLOAD_URL


def fetch_hpa(refresh: bool = False) -> Path:
    raw = RAW_DIR / "rna_tissue_consensus.tsv.zip"
    if refresh or not raw.exists():
        cands = [HPA_DOWNLOAD_URL,
                 "https://www.proteinatlas.org/download/tsv/rna_tissue_consensus.tsv.zip",
                 "https://v24.proteinatlas.org/download/tsv/rna_tissue_consensus.tsv.zip",
                 "https://v23.proteinatlas.org/download/rna_tissue_consensus.tsv.zip"]
        errs = []
        for u in dict.fromkeys(cands):
            try:
                r = requests.get(u, timeout=300)
                r.raise_for_status()
                if r.content[:2] != b"PK":
                    raise RuntimeError("not a zip file")
                raw.write_bytes(r.content)
                print(f"[expr] downloaded {u}")
                break
            except Exception as e:                      # try the next known location
                errs.append(f"{u}: {e}")
        else:
            raise RuntimeError("HPA download failed at all known URLs:\n  " + "\n  ".join(errs) +
                               "\nDownload rna_tissue_consensus.tsv.zip manually from "
                               "https://www.proteinatlas.org/about/download and put it in data/raw/")
    with zipfile.ZipFile(raw) as z:
        name = z.namelist()[0]
        df = pd.read_csv(io.BytesIO(z.read(name)), sep="\t")
    need = {"Gene name", "Tissue", "nTPM"}
    if not need <= set(df.columns):
        raise RuntimeError(f"Unexpected HPA columns {list(df.columns)}; expected {need}")
    out = df.rename(columns={"Gene name": "gene", "Tissue": "tissue", "nTPM": "value"})[["gene", "tissue", "value"]]
    path = DATA_DIR / "expression_hpa.csv"
    out.to_csv(path, index=False)
    print(f"[expr] HPA: {out['gene'].nunique()} genes x {out['tissue'].nunique()} tissues -> {path}")
    return path


def import_external(path: str, resource: str) -> Path:
    df = pd.read_csv(path, sep=None, engine="python")
    need = {"gene_symbol", "tissue", "value"}
    if not need <= set(df.columns):
        raise ValueError(f"{path} must have columns {need}, found {list(df.columns)}")
    out = df.rename(columns={"gene_symbol": "gene"})[["gene", "tissue", "value"]]
    p = DATA_DIR / f"expression_{resource}.csv"
    out.to_csv(p, index=False)
    print(f"[expr] {resource}: {out['gene'].nunique()} genes x {out['tissue'].nunique()} tissues -> {p}")
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--bgee")
    ap.add_argument("--gxa")
    a = ap.parse_args()
    fetch_hpa(a.refresh)
    if a.bgee:
        import_external(a.bgee, "bgee")
    if a.gxa:
        import_external(a.gxa, "gxa")
