"""
models/ranking.py
Rank-based reporting of the family scores.  A binary "candidate" flag depends on a threshold (and on how
"experimentally supported" is defined); the ORDER of the orphans by a family score does not.  For every G protein
family the predictable orphans are ranked by the family score (1 = most likely) and reported with their
percentile; the top-k per family form a shortlist for testing.
"""
import numpy as np
import pandas as pd


def rank_columns(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """scores (n,) -> (rank 1..n with 1 = highest score, percentile 0-100 with 100 = highest). Ties keep input order."""
    order = np.argsort(-scores, kind="stable")
    rank = np.empty(len(scores), int)
    rank[order] = np.arange(1, len(scores) + 1)
    pct = 100.0 * (1.0 - (rank - 1) / max(len(scores) - 1, 1))
    return rank, pct


def shortlist(df: pd.DataFrame, families: list, k: int = 10) -> pd.DataFrame:
    """df: predicted orphans with columns gene, uniprot_id, fam_p_<family>, rank_<family>, pct_<family>,
    family_candidates.  -> long table: the k highest-scoring orphans per family."""
    rows = []
    for fam in families:
        if f"rank_{fam}" not in df:
            continue
        top = df.sort_values(f"rank_{fam}").head(k)
        for _, r in top.iterrows():
            flagged = fam in str(r.get("family_candidates", "")).split("|")
            rows.append({"family": fam, "rank": int(r[f"rank_{fam}"]), "gene": r["gene"], "uniprot_id": r["uniprot_id"],
                         "score": r[f"fam_p_{fam}"], "percentile": round(float(r[f"pct_{fam}"]), 1),
                         "flagged_by_threshold": flagged})
    return pd.DataFrame(rows)
