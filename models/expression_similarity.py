"""
models/expression_similarity.py
Receptor-to-receptor tissue-expression similarity (axis B).

For every resource (HPA, optionally Bgee / Expression Atlas) a receptor is a vector over tissues,
log2(value+1). Similarity between two receptors = Spearman correlation of those vectors
(rank-based, robust to the huge dynamic range of RNA data). When several resources are
available the per-resource similarities are averaged over the resources that contain BOTH
receptors. Receptors absent from every resource get NaN (reported, never imputed).

RESULT: this axis does not work, and that is a finding, not a bug.

Measured on 184 labelled Class A receptors with the ICL2+TM5in+TM6in representation (see
outputs/cv_summary.json):
    macro-F1 0.373  against its OWN permutation null of 0.394  -> below chance
    top-1 0.543     (the kNN-on-sequence baseline reaches 0.571)
    fusion weight 0.000, assigned by the rule in train.py, not by hand
    "NOT above chance" in all three homology strata, including the hardest quartile
This is NOT a coverage problem: 258 of 259 receptors have an expression profile. Co-expression
genuinely does not predict which G protein a Class A receptor couples to, at least at the
tissue-level resolution of HPA consensus RNA data.

The axis is deliberately KEPT rather than deleted:
  * a negative result that was measured the same way as the positive ones is worth reporting, and
    it is the only axis here that is independent of sequence - so its failure bounds what the
    sequence-based axes could be accused of merely rediscovering;
  * it is the live demonstration that the fusion rule can zero an axis out, which is the claim the
    weighting scheme rests on;
  * agents/specialist_agents.py reports it to the reader labelled as weak, indirect evidence, and
    that honesty is only meaningful if the number behind it is shown.
Do not quietly re-weight it. If a future run gives it a non-zero weight, check whether the
permutation null was computed on the same out-of-fold matrix before believing it.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR

MIN_TISSUES = 10


def load_resources() -> dict[str, pd.DataFrame]:
    """-> {resource: wide DataFrame gene x tissue (log2(value+1))} for every expression_*.csv present."""
    out = {}
    for p in sorted(DATA_DIR.glob("expression_*.csv")):
        long = pd.read_csv(p)
        wide = long.pivot_table(index="gene", columns="tissue", values="value", aggfunc="max")
        out[p.stem.replace("expression_", "")] = np.log2(wide.fillna(0.0) + 1.0)
    if not out:
        raise FileNotFoundError("No data/expression_*.csv. Run `python -m data.fetch_expression` first.")
    return out


def tissue_specificity_tau(vec: np.ndarray) -> float:
    """Tau index (0 = ubiquitous, 1 = tissue-specific); NaN if no expression."""
    if vec.max() <= 0:
        return float("nan")
    x = vec / vec.max()
    return float((1 - x).sum() / (len(x) - 1))


class ExpressionSimilarity:
    def __init__(self, resources: dict[str, pd.DataFrame] | None = None):
        self.res = resources if resources is not None else load_resources()

    def similarity_matrix(self, genes: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
        """(N,N) mean Spearman over resources + per-gene coverage table."""
        n = len(genes)
        acc, cnt = np.zeros((n, n)), np.zeros((n, n))
        cov = {g: [] for g in genes}
        for rname, wide in self.res.items():
            have = [g in wide.index for g in genes]
            for g, h in zip(genes, have):
                if h:
                    cov[g].append(rname)
            idx = [i for i, h in enumerate(have) if h]
            if len(idx) < 2:
                continue
            sub = wide.loc[[genes[i] for i in idx]]
            if sub.shape[1] < MIN_TISSUES:
                raise ValueError(f"resource {rname} has only {sub.shape[1]} tissues")
            ranks = sub.rank(axis=1).to_numpy()
            ranks = ranks - ranks.mean(1, keepdims=True)
            norm = np.linalg.norm(ranks, axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                s = (ranks @ ranks.T) / np.outer(norm, norm)       # NaN for flat (all-zero) profiles
            ok = np.isfinite(s)
            ii = np.array(idx)
            acc[np.ix_(ii, ii)] += np.where(ok, s, 0.0)
            cnt[np.ix_(ii, ii)] += ok
        with np.errstate(invalid="ignore", divide="ignore"):
            S = np.where(cnt > 0, acc / cnt, np.nan)
        np.fill_diagonal(S, np.where(np.diag(cnt) > 0, 1.0, np.nan))
        cov_df = pd.DataFrame({"gene": genes, "resources": [",".join(cov[g]) for g in genes]})
        return S, cov_df

    @staticmethod
    def neighbours(S: np.ndarray, i: int, ref_idx: np.ndarray, top_k: int = 5):
        """Most expression-similar reference receptors for receptor i (self excluded)."""
        row = S[i, ref_idx].copy()
        row[ref_idx == i] = np.nan
        order = np.argsort(-np.where(np.isnan(row), -np.inf, row))[:top_k]
        return [(int(ref_idx[j]), float(row[j])) for j in order if np.isfinite(row[j])]


def expression_vote(S: np.ndarray, Y_ref: np.ndarray, ref_idx: np.ndarray, query_idx: np.ndarray,
                    groups: np.ndarray | None = None, top_k: int = 5, temperature: float = 0.2) -> np.ndarray:
    """
    Similarity-weighted coupling vote of the top_k most expression-similar LABELLED receptors.
    Rows with no usable neighbour return the class prior (flagged by uniform output).
    groups: if given, references sharing the query's group are masked (orphan-like evaluation).
    """
    C = Y_ref.shape[1]
    prior = Y_ref.sum(0) / Y_ref.sum()
    out = np.tile(prior, (len(query_idx), 1))
    for r, qi in enumerate(query_idx):
        s = S[qi, ref_idx].copy()
        s[ref_idx == qi] = np.nan
        if groups is not None:
            s[groups[ref_idx] == groups[qi]] = np.nan
        ok = np.flatnonzero(np.isfinite(s))
        if len(ok) == 0:
            continue
        top = ok[np.argsort(-s[ok])[:top_k]]
        w = np.exp(s[top] / temperature)
        yy = Y_ref[top] / np.maximum(Y_ref[top].sum(1, keepdims=True), 1)
        v = (w[:, None] * yy).sum(0)
        out[r] = v / v.sum()
    return out


def expression_knn_cv(S: np.ndarray, Y: np.ndarray, labelled_idx: np.ndarray, groups_lab: np.ndarray,
                      n_splits: int = 5, repeats: int = 3):
    """Cross-validated skill of the expression axis alone (labelled receptors only)."""
    from models.evaluation import cross_validate
    groups_full = np.full(S.shape[0], -1)
    groups_full[labelled_idx] = groups_lab

    def fp(tr, te):
        return expression_vote(S, Y[tr], labelled_idx[tr], labelled_idx[te], groups_full)
    return cross_validate(fp, Y, groups_lab, None, n_splits, repeats)
