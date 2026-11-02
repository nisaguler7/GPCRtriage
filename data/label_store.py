"""
data/label_store.py
Provenance-tracked G-protein coupling labels.

Every label row must say WHERE it came from (source, URL, retrieval date).
Rows typed by hand or recalled from memory are never accepted as "verified".

Schema of data/verified_coupling_labels.csv
  entry_name, uniprot_id, gene_symbol, family,
  primary    -> '|'-joined subset of GPROTEIN_CLASSES (primary transduction)
  secondary  -> '|'-joined subset (secondary transduction; may be empty)
  source, source_url, retrieved

Absence of a coupling in a database is NOT evidence of non-coupling, so labels
are multi-hot "positives" only; evaluation accounts for this (see evaluation.py).
"""
from __future__ import annotations
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR, GPROTEIN_CLASSES, CLASS_TO_IDX

VERIFIED_PATH = DATA_DIR / "verified_coupling_labels.csv"
LEGACY_PATH   = DATA_DIR / "coupling_labels.csv"
ALLOWED_SOURCES = ("GtoPdb", "GPCRdb", "IUPHAR")       # primary databases only
REQUIRED_COLS = ["entry_name", "uniprot_id", "primary", "source", "source_url", "retrieved"]


def _split(cell) -> list[str]:
    if cell is None or (isinstance(cell, float) and np.isnan(cell)) or str(cell).strip() == "":
        return []
    return [c.strip() for c in str(cell).split("|") if c.strip()]


def validate_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Raise on anything that would let an unverifiable label into training."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"verified label file lacks columns: {missing}")
    bad_src = ~df["source"].isin(ALLOWED_SOURCES)
    if bad_src.any():
        raise ValueError("Rows with non-primary/unknown source:\n"
                         f"{df.loc[bad_src, ['entry_name', 'source']].head()}")
    for col in ("primary", "secondary"):
        if col not in df.columns:
            continue
        for i, cell in df[col].items():
            unknown = set(_split(cell)) - set(GPROTEIN_CLASSES)
            if unknown:
                raise ValueError(f"row {i} ({df.at[i, 'entry_name']}): unknown class {unknown}")
    if df["entry_name"].duplicated().any():
        raise ValueError("duplicate entry_name in label file")
    if df["primary"].map(lambda c: len(_split(c)) == 0).any():
        raise ValueError("a row has an empty 'primary' coupling; drop it instead")
    return df


def to_matrices(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """-> (Y_primary, Y_secondary), both (N, n_classes) float32 multi-hot."""
    n, c = len(df), len(GPROTEIN_CLASSES)
    yp, ys = np.zeros((n, c), np.float32), np.zeros((n, c), np.float32)
    for i, (p, s) in enumerate(zip(df["primary"], df.get("secondary", [""] * n))):
        for g in _split(p):
            yp[i, CLASS_TO_IDX[g]] = 1.0
        for g in _split(s):
            ys[i, CLASS_TO_IDX[g]] = 1.0
    return yp, ys


def load_labels(allow_legacy: bool = False) -> tuple[pd.DataFrame, str]:
    """
    Returns (labels_df, provenance) where provenance is 'verified' or 'legacy_unverified'.
    The legacy file (33 hand-typed rows from the first prototype) is only used when
    the caller explicitly opts in, and everything downstream is then tagged unverified.
    """
    if VERIFIED_PATH.exists():
        df = validate_labels(pd.read_csv(VERIFIED_PATH, dtype=str).fillna(""))
        return df, "verified"
    if not allow_legacy:
        raise FileNotFoundError(
            f"{VERIFIED_PATH} not found. Run `python -m data.fetch_verified_labels` on a machine "
            "with internet access (GtoPdb / GPCRdb / UniProt). To smoke-test with the old 33 "
            "hand-typed labels pass --allow-legacy (results are then NOT publishable).")
    warnings.warn("USING LEGACY UNVERIFIED LABELS (33 hand-typed rows). Not for publication.")
    old = pd.read_csv(LEGACY_PATH)
    df = pd.DataFrame({"entry_name": old["entry_name"], "uniprot_id": "", "gene_symbol": "",
                       "family": "", "primary": old["gprotein_class"], "secondary": "",
                       "source": "legacy", "source_url": "", "retrieved": ""})
    return df, "legacy_unverified"
