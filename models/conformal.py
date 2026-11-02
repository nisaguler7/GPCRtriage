"""
models/conformal.py
Split / cross-conformal prediction written out explicitly (no MAPIE dependency, no fallback).

The prototype wrapped the call in try/except and, on ANY failure, returned plain XGBoost with
prediction sets that contained every class - i.e. "conformal" silently did nothing. Here:
  * calibration uses OUT-OF-FOLD probabilities from grouped CV (every labelled receptor is a
    calibration point, and each score comes from a model that never saw its family);
  * too few calibration points -> ValueError, never a degraded substitute;
  * `coverage_check` re-measures empirical coverage with grouped cross-validation and
    `assert_coverage` raises if it falls below 1-alpha-tolerance.

Score: s_i = 1 - max_{c in true classes} p_i[c]   (set is "correct" if it contains >=1
primary coupling). Prediction set: {c : p[c] >= 1 - qhat}.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CONFORMAL_ALPHA, CONFORMAL_MIN_CALIB


def _scores(probs: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return 1.0 - np.where(Y > 0, probs, -np.inf).max(axis=1)


def _qhat(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1.0:
        raise ValueError(f"{n} calibration points cannot give {1 - alpha:.0%} coverage; "
                         f"need at least {int(np.ceil(1 / alpha)) - 1}")
    return float(np.quantile(scores, level, method="higher"))


class ConformalSets:
    def __init__(self, alpha: float = CONFORMAL_ALPHA):
        self.alpha, self.qhat, self.n_calib = alpha, None, 0

    def calibrate(self, oof_probs: np.ndarray, Y: np.ndarray) -> "ConformalSets":
        if len(Y) < CONFORMAL_MIN_CALIB:
            raise ValueError(f"Only {len(Y)} labelled receptors for conformal calibration "
                             f"(< {CONFORMAL_MIN_CALIB}). Expand the verified label set; "
                             "refusing to emit uncalibrated 'conformal' sets.")
        self.qhat = _qhat(_scores(oof_probs, Y), self.alpha)
        self.n_calib = len(Y)
        return self

    def predict_sets(self, probs: np.ndarray) -> np.ndarray:
        """(N, C) boolean membership. An empty row means 'no class is plausible at this level'."""
        if self.qhat is None:
            raise RuntimeError("ConformalSets not calibrated")
        return probs >= (1.0 - self.qhat)


def coverage_check(oof_probs: np.ndarray, Y: np.ndarray, groups: np.ndarray,
                   alpha: float = CONFORMAL_ALPHA, n_splits: int = 5, repeats: int = 5, seed: int = 0) -> dict:
    """Calibrate on some groups, measure coverage on held-out groups (repeated)."""
    from models.evaluation import grouped_splits
    covs, sizes, empties = [], [], []
    for _, tr, te in grouped_splits(Y, groups, n_splits, repeats, seed):
        cs = ConformalSets(alpha).calibrate(oof_probs[tr], Y[tr])
        sets = cs.predict_sets(oof_probs[te])
        covs.append(((sets & (Y[te] > 0)).any(1)).mean())
        sizes.append(sets.sum(1).mean())
        empties.append((sets.sum(1) == 0).mean())
    return {"target": 1 - alpha, "coverage_mean": float(np.mean(covs)), "coverage_sd": float(np.std(covs)),
            "mean_set_size": float(np.mean(sizes)), "empty_set_rate": float(np.mean(empties)),
            "n_checks": len(covs)}


def assert_coverage(report: dict, tolerance: float = 0.05):
    if report["coverage_mean"] < report["target"] - tolerance:
        raise AssertionError(f"Conformal coverage {report['coverage_mean']:.3f} < target "
                             f"{report['target']:.2f} - {tolerance}. Sets are NOT calibrated.")
