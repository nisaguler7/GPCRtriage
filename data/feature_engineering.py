"""
data/feature_engineering.py
ESM-2 embeddings + labels + groups + expression similarity -> one HDF5 feature store.

Store layout (all receptors in one table so indices line up everywhere):
  /receptors/embeddings   (N, D)     mean-pooled ESM-2 (model name in attrs['esm_model'])
  /receptors/entry_names, uniprot_ids, gene_symbols, families   JSON lists in attrs
  /receptors/is_orphan, is_pseudogene                          bool arrays
      (is_pseudogene is all-False by construction: assemble_table excludes pseudogenes, which encode
       no receptor protein. The column stays so downstream code keeps a defined contract. Excluded
       receptors and the reason are listed in data/raw/excluded_pseudogenes.tsv.)
  /labels/index           indices (into receptors) of labelled, non-orphan receptors
  /labels/Y, /labels/Y_secondary   multi-hot (n_lab, 4)
  /labels/groups                   CV group id per labelled receptor
  /expression/S, /expression/coverage    receptor x receptor similarity (optional)
attrs['label_provenance'] = 'verified' | 'legacy_unverified'
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (DATA_DIR, RAW_DIR, DEVICE, ESM_MODEL_NAME, ESM_VARIANTS, MAX_SEQ_LEN, PSEUDOGENES,
                    PSEUDO_LABEL_SIM_THRESHOLD, HOMOLOGY_TOP_K)

FEATURE_STORE = DATA_DIR / "feature_store.h5"
EXCLUDED_PSEUDOGENES = RAW_DIR / "excluded_pseudogenes.tsv"


# ── ESM-2 ─────────────────────────────────────────────────────────────────────

def load_esm2(name: str = ESM_MODEL_NAME):
    import esm                                    # pip install fair-esm
    model, alphabet = esm.pretrained.load_model_and_alphabet(name)
    model = model.to(DEVICE).eval()
    if DEVICE == "cuda":
        model = model.half()
    return model, alphabet.get_batch_converter(), ESM_VARIANTS[name][1]


def compute_esm2_embeddings(seqs: list[str], names: list[str], name: str = ESM_MODEL_NAME,
                            batch_size: int = 4, masks: list | None = None):
    """-> emb (N, D) mean over the whole sequence.  With `masks` (one dict region->bool array per sequence)
    also returns {region: (N, D)} mean over the region's residues (NaN where the region is empty)."""
    import torch
    from tqdm import tqdm
    model, conv, last = load_esm2(name)
    out = []
    order = np.argsort([len(s) for s in seqs])                 # similar lengths per batch
    reg_names = sorted(masks[0]) if masks else []
    reg_out: dict[str, dict] = {k: {} for k in reg_names}
    with torch.no_grad():
        for i in tqdm(range(0, len(seqs), batch_size), desc=f"ESM-2 {name}"):
            idx = order[i:i + batch_size]
            data = [(names[j], seqs[j][:MAX_SEQ_LEN]) for j in idx]
            _, _, toks = conv(data)
            rep = model(toks.to(DEVICE), repr_layers=[last])["representations"][last].float()
            for r, (_, s) in enumerate(data):
                res = rep[r, 1:len(s) + 1]
                out.append((idx[r], res.mean(0).cpu().numpy()))
                if masks:
                    for k in reg_names:
                        m = torch.tensor(masks[idx[r]][k][:len(s)], device=res.device)
                        reg_out[k][idx[r]] = (res[m].mean(0).cpu().numpy() if bool(m.any())
                                              else np.full(res.shape[1], np.nan, np.float32))
    emb = np.zeros((len(seqs), len(out[0][1])), np.float32)
    for j, e in out:
        emb[j] = e
    if not masks:
        return emb
    regions = {k: np.stack([reg_out[k][j] for j in range(len(seqs))]).astype(np.float32) for k in reg_names}
    return emb, regions


def _region_masks_for(df) -> list | None:
    """Per-receptor region masks from data/gpcrdb_residues.json (None if the file is absent)."""
    path = DATA_DIR / "gpcrdb_residues.json"
    if not path.exists():
        return None
    from data.regions import region_masks, REGION_NAMES
    ann = json.loads(path.read_text())
    masks = []
    for _, r in df.iterrows():
        if r["uniprot_id"] in ann and len(ann[r["uniprot_id"]]["segments"]) == len(r["sequence"]):
            masks.append(region_masks(ann[r["uniprot_id"]]["segments"], ann[r["uniprot_id"]].get("generic")))
        else:
            masks.append({k: np.zeros(len(r["sequence"]), bool) for k in REGION_NAMES})
    print(f"[features] GPCRdb segment annotation for {sum(len(a['segments']) > 0 for a in ann.values())} receptors; "
          f"{sum(not any(m[k].any() for k in m) for m in masks)} without (they fall back to whole-sequence vectors)")
    return masks


# ── Assemble table ────────────────────────────────────────────────────────────

def assemble_table(allow_legacy: bool = False):
    """-> (receptor_df, Y, Ys, label_idx, provenance). Orphans come from the IUPHAR list."""
    from data.data_fetcher import load_orphan_list
    from data.label_store import load_labels, to_matrices
    seq = pd.read_csv(DATA_DIR / "sequences.csv").drop_duplicates("uniprot_id")
    labels, prov = load_labels(allow_legacy)

    orph = pd.DataFrame(load_orphan_list())
    orph = orph.rename(columns={"accession": "uniprot_id"})[["entry_name", "uniprot_id", "name"]]
    orph["is_orphan"], orph["family"], orph["gene_symbol"] = True, "orphan", orph["name"]

    if prov == "legacy_unverified":
        legacy = pd.read_csv(DATA_DIR / "class_a_gpcrs.csv")
        legacy = legacy[~legacy["is_orphan"]][["entry_name", "uniprot_id", "name", "family"]]
        labels = labels.drop(columns=["uniprot_id", "family"]).merge(legacy, on="entry_name", how="inner")
        labels["gene_symbol"] = labels["name"]
    lab = labels[["entry_name", "uniprot_id", "gene_symbol", "family"]].copy()
    lab["is_orphan"] = False
    lab = lab[~lab["entry_name"].isin(orph["entry_name"])]       # IUPHAR orphans are never training data

    df = pd.concat([lab, orph[["entry_name", "uniprot_id", "gene_symbol", "family", "is_orphan"]]],
                   ignore_index=True)

    # A pseudogene encodes no receptor protein, so there is no coupling to predict. Such receptors are
    # dropped here instead of being carried through the pipeline: the previous behaviour gave them a
    # placeholder "M" sequence and a zeroed embedding, which produced a row whose only content was
    # "not predictable" - in the feature store, in orphan_predictions.csv and in the application.
    # The exclusion and its reason are written to data/raw/excluded_pseudogenes.tsv for the methods
    # section. The downstream pseudogene handling (utils/fusion.py, the application) is kept as a
    # safety net in case a flagged receptor ever re-enters the table.
    df["is_pseudogene"] = df["entry_name"].isin(PSEUDOGENES)
    if df["is_pseudogene"].any():
        ex = df[df["is_pseudogene"]].copy()
        ex["reason"] = ex["entry_name"].map(PSEUDOGENES).fillna("flagged pseudogene")
        ex[["entry_name", "uniprot_id", "gene_symbol", "is_orphan", "reason"]].to_csv(
            EXCLUDED_PSEUDOGENES, sep="\t", index=False)
        n_lab = int((~ex["is_orphan"]).sum())
        print(f"[features] excluded {len(ex)} pseudogene(s) "
              f"({int(ex['is_orphan'].sum())} orphan, {n_lab} labelled): "
              f"{ex['entry_name'].tolist()} -> {EXCLUDED_PSEUDOGENES}")
        if n_lab:
            print(f"[features] WARNING: {n_lab} of them carried coupling labels; the labelled-set size "
                  "changes, so re-run the cross-validation before comparing to earlier numbers.")
        df = df[~df["is_pseudogene"]].reset_index(drop=True)
        lab = lab[~lab["entry_name"].isin(ex["entry_name"])]

    df = df.merge(seq[["uniprot_id", "sequence"]], on="uniprot_id", how="left")
    missing = df[df["sequence"].isna()]
    if len(missing):
        raise RuntimeError(f"{len(missing)} receptors without sequence, e.g. {missing['entry_name'].tolist()[:5]}. "
                           "Re-run data.fetch_verified_labels / fetch sequences.")
    lab_rows = labels.set_index("entry_name").loc[lab["entry_name"]].reset_index()
    Y, Ys = to_matrices(lab_rows)
    label_idx = np.flatnonzero(~df["is_orphan"].to_numpy())
    return df, Y, Ys, label_idx, prov


def build_feature_store(allow_legacy: bool = False, force: bool = False, esm_name: str = ESM_MODEL_NAME,
                        batch_size: int = 4, with_expression: bool = True) -> None:
    from models.evaluation import make_groups
    if FEATURE_STORE.exists() and not force:
        print("[features] store exists (use --force to rebuild)")
        return
    df, Y, Ys, label_idx, prov = assemble_table(allow_legacy)
    # Invariant, not a tautology: assemble_table is the only place that drops pseudogenes, so this
    # guard is what fails loudly if that filter is ever edited away. tests/test_exclusions.py checks
    # the same thing on the written store and on the orphan predictions.
    if df["entry_name"].isin(PSEUDOGENES).any():
        raise RuntimeError(
            f"pseudogene(s) reached the feature store: {df.loc[df['entry_name'].isin(PSEUDOGENES), 'entry_name'].tolist()}. "
            "They encode no receptor protein; assemble_table must exclude them.")
    masks = _region_masks_for(df)
    res = compute_esm2_embeddings(df["sequence"].tolist(), df["entry_name"].tolist(), esm_name, batch_size, masks)
    emb, regions = (res if masks else (res, {}))
    # (no placeholder rows to zero out: assemble_table drops pseudogenes, so every row here has a
    #  real UniProt sequence and a genuine embedding)
    fams = df["family"].iloc[label_idx].tolist()
    groups = make_groups(emb[label_idx], fams)

    S = cov = None
    if with_expression:
        try:
            from models.expression_similarity import ExpressionSimilarity
            S, cov_df = ExpressionSimilarity().similarity_matrix(df["gene_symbol"].tolist())
            cov = cov_df["resources"].to_numpy().astype("S")
            print(f"[features] expression coverage: {(cov != b'').sum()}/{len(cov)} receptors have a profile")
        except FileNotFoundError as e:
            print(f"[features] expression axis skipped: {e}")

    with h5py.File(FEATURE_STORE, "w") as f:
        g = f.create_group("receptors")
        g.create_dataset("embeddings", data=emb, compression="gzip")
        g.create_dataset("is_orphan", data=df["is_orphan"].to_numpy())
        g.create_dataset("is_pseudogene", data=df["is_pseudogene"].to_numpy())
        g.attrs["esm_model"] = esm_name
        if regions:
            rg = f.create_group("regions")
            for k, v in regions.items():
                rg.create_dataset(k, data=v, compression="gzip")
            rg.attrs["names"] = json.dumps(sorted(regions))
        for k, col in [("entry_names", "entry_name"), ("uniprot_ids", "uniprot_id"),
                       ("gene_symbols", "gene_symbol"), ("families", "family")]:
            g.attrs[k] = json.dumps(df[col].fillna("").tolist())
        lg = f.create_group("labels")
        lg.create_dataset("index", data=label_idx)
        lg.create_dataset("Y", data=Y)
        lg.create_dataset("Y_secondary", data=Ys)
        from data.build_experimental_support import load_matrix
        Yexp = load_matrix(df.iloc[label_idx])
        lg.create_dataset("Y_experimental", data=Yexp)
        lg.attrs["n_experimental_positives"] = int(Yexp.sum())
        lg.create_dataset("groups", data=groups)
        lg.attrs["label_provenance"] = prov
        if S is not None:
            eg = f.create_group("expression")
            eg.create_dataset("S", data=S, compression="gzip")
            eg.create_dataset("coverage", data=cov)
    print(f"[features] wrote {FEATURE_STORE}: {len(df)} receptors "
          f"({int(df['is_orphan'].sum())} orphans, {len(label_idx)} labelled, provenance={prov})")


def _select_representation(emb, f, spec: str):
    """spec: 'whole' (default) or region names joined by '+', e.g. 'IC_union' or 'whole+IC_union'.
    Regions that are empty for a receptor fall back to its whole-sequence vector."""
    parts = []
    for tok in [t.strip() for t in spec.split("+") if t.strip()]:
        if tok == "whole":
            parts.append(emb)
            continue
        if "regions" not in f or tok not in f["regions"]:
            raise RuntimeError(f"AGENTGPCR_REPR='{spec}': region '{tok}' not in the feature store. Run "
                               "`python -m data.fetch_gpcrdb_residues` and rebuild with "
                               "`python -m data.feature_engineering --force`.")
        v = f["regions"][tok][:].copy()
        bad = np.isnan(v).any(1)
        v[bad] = emb[bad]
        parts.append(v)
    return np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]


def region_vectors() -> dict:
    """{region: (N, D)} (NaN rows filled with the whole-sequence vector) for ablations."""
    with h5py.File(FEATURE_STORE, "r") as f:
        whole = f["receptors/embeddings"][:]
        if "regions" not in f:
            return {}
        return {k: _select_representation(whole, f, k) for k in json.loads(f["regions"].attrs["names"])}


def load_feature_store() -> dict:
    if not FEATURE_STORE.exists():
        raise FileNotFoundError(f"{FEATURE_STORE} missing. Run train.py (step 2) first.")
    with h5py.File(FEATURE_STORE, "r") as f:
        if "receptors" not in f:
            raise RuntimeError("Old-format feature store (prototype). Rebuild with --force.")
        r, l = f["receptors"], f["labels"]
        emb_whole = r["embeddings"][:]
        spec = os.environ.get("AGENTGPCR_REPR", "whole")
        emb = emb_whole if spec == "whole" else _select_representation(emb_whole, f, spec)
        names = json.loads(r.attrs["entry_names"])
        is_orphan, is_pseudo = r["is_orphan"][:], r["is_pseudogene"][:]
        li = l["index"][:]
        oi = np.flatnonzero(is_orphan)
        st = {
            "esm_model": r.attrs["esm_model"], "provenance": l.attrs["label_provenance"],
            "emb": emb, "emb_whole": emb_whole, "repr": spec, "names": names,
            "uniprot": json.loads(r.attrs["uniprot_ids"]), "genes": json.loads(r.attrs["gene_symbols"]),
            "families": json.loads(r.attrs["families"]), "is_orphan": is_orphan, "is_pseudogene": is_pseudo,
            "label_idx": li, "orphan_idx": oi,
            "Y": l["Y"][:], "Ys": l["Y_secondary"][:], "groups": l["groups"][:],
            "Yexp": l["Y_experimental"][:] if "Y_experimental" in l else np.zeros_like(l["Y"][:]),
            "S_expr": f["expression/S"][:] if "expression" in f else None,
        }
    gf = np.full(len(names), -1, dtype=np.int64)
    gf[li] = st["groups"]
    st["groups_full"] = gf
    # convenience / backward-compatible views
    st["no_embs"], st["no_names"] = emb[li], [names[i] for i in li]
    st["no_labels"] = st["Y"].argmax(1)
    st["o_embs"], st["o_names"] = emb[oi], [names[i] for i in oi]
    st["o_uniprot"] = [st["uniprot"][i] for i in oi]
    st["o_pseudogene"] = is_pseudo[oi]
    st["o_gene"] = [st["genes"][i] for i in oi]
    return st


def nearest_labeled_neighbor(q: np.ndarray, ref: np.ndarray, ref_names: list[str], threshold: float):
    s = (ref / np.linalg.norm(ref, axis=1, keepdims=True)) @ (q / np.linalg.norm(q))
    j = int(s.argmax())
    return j, float(s[j]), bool(s[j] >= threshold)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-legacy", action="store_true")
    a = ap.parse_args()
    build_feature_store(a.allow_legacy, a.force)
    s = load_feature_store()
    print({k: (v.shape if hasattr(v, "shape") else type(v).__name__) for k, v in s.items()})
