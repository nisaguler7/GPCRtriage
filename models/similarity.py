"""
models/similarity.py
Cosine similarity between mean-pooled ESM-2 vectors AFTER centring and scaling with the reference set.
Raw mean-pooled ESM vectors share a large common component, so raw cosine is 0.9+ for almost any pair and
nearest neighbours are dominated by that offset (not by sequence/functional relatedness). Reference statistics
come from the reference (training) set only, so no information leaks from held-out receptors.
"""
from __future__ import annotations
import numpy as np


def centred_cos(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(Nq, D) x (Nr, D) -> (Nq, Nr) cosine of vectors z-scored with ref's mean/std."""
    mu, sd = ref.mean(0, keepdims=True), ref.std(0, keepdims=True) + 1e-6
    zq, zr = (q - mu) / sd, (ref - mu) / sd
    zq = zq / (np.linalg.norm(zq, axis=1, keepdims=True) + 1e-9)
    zr = zr / (np.linalg.norm(zr, axis=1, keepdims=True) + 1e-9)
    return zq @ zr.T
