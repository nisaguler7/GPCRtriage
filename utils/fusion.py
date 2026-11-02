"""
utils/fusion.py
Fuses the independent evidence axes into one prediction record per orphan + assigns tiers.

Axes fused (each gives a probability vector over Gs / Gi/o / Gq/11 / G12/13):
  dl     MLP ensemble (MC-Dropout mean)            models/dl_model.py
  maml   neighbour-conditioned MAML                models/maml.py
  ml     homology-aware XGBoost                    models/ml_model.py
  expr   expression-similarity vote (optional)     models/expression_similarity.py

`predicted_class` here is the TOP-1 CONVENIENCE, not the pipeline's primary output. It forces one
class on a receptor that may couple to several, and it can never emit G12/13 (no receptor has G12/13
as its only primary coupling). The primary output is the per-family multi-label head
(models/multilabel.py); `conformal_set` is the calibrated statement. Keep that order in anything a
reader sees.

Weights are NOT hand-set: train.py writes outputs/fusion_weights.json, proportional to each axis's
grouped-CV macro-F1 gain over the majority baseline (axes that do not beat it get weight 0).
NOTE: that rule is derived from a top-1 metric, which is now the secondary output. It was declared
in advance and has NOT been changed, so the weights below still come from macro-F1; re-deriving them
from per-family AUROC gain is a deliberate open decision, not an oversight.

Tiers (deterministic, documented in the paper)
  Tier 1  all active supervised axes agree on the top class AND the conformal set is exactly that one
          class AND, IF outputs/tier_threshold.json names a cut, the similarity to the nearest labelled
          receptor clears it (models/tier_threshold.py).
          History, because the condition has now been wrong twice: it began as "top quartile of
          labelled-labelled similarities", which no orphan could reach because that reference
          distribution is built from family mates (median orphan percentile 0.08, 0/75 at tier 1 - see
          nn_similarity_percentiles below). It was replaced by a cut learned from cross-validation,
          which on one run looked significant at the top decile (+0.202, CI excluding 0) and on the
          next did not (+0.117, CI including 0) - the effect was never monotone in the cut and did not
          survive a change of the reference axis. tier_threshold.py's pre-declared rule now reports no
          admissible cut, so the condition is skipped and tier 1 rests on unanimity plus a singleton
          conformal set. Every record carries homology_cut / homology_ok so this is auditable.
  Tier 2  at least 3 of the 4 supervised axes (dl, lr, maml, ml) vote for the fused top class
  Tier 3  otherwise (the expression axis never counts as a vote)
The plain-language wording shown to readers is config.TIER_LABELS; keep it in step with this rule.
Pseudogene flag -> status 'not_predictable'; no probabilities are produced.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import IDX_TO_CLASS, CONFIDENCE_HIGH_THRESHOLD, OUTPUT_DIR, PSEUDOGENES, GPROTEIN_CLASSES

WEIGHTS_PATH = OUTPUT_DIR / "fusion_weights.json"


def load_weights(axes: list[str]) -> tuple[dict, bool]:
    """-> (weights over `axes`, from_cv). Falls back to uniform and says so."""
    if WEIGHTS_PATH.exists():
        w = json.loads(WEIGHTS_PATH.read_text())
        w = {a: float(w.get(a, 0.0)) for a in axes}
        if sum(w.values()) > 0:
            s = sum(w.values())
            return {a: v / s for a, v in w.items()}, True
    return {a: 1.0 / len(axes) for a in axes}, False


def nn_similarity_percentiles(label_emb: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
    """Nearest-neighbour cosine for every labelled receptor, EXCLUDING its own CV group (family).

    Excluding the family is what makes this comparable to an orphan's value. With the family left in,
    a labelled receptor's nearest neighbour is almost always a family mate, so the distribution is
    built from family similarities and sits far above anything an orphan can reach: orphans landed at
    a median percentile of 0.08 and tier 1 was unreachable by construction. With the family excluded
    the two distributions coincide (see outputs/tier_threshold.json: medians 0.476 vs 0.472, 97 %
    overlap), which is what licenses using a cut learned on labelled receptors for orphans.
    """
    e = label_emb / np.linalg.norm(label_emb, axis=1, keepdims=True)
    s = e @ e.T
    if groups is None:
        np.fill_diagonal(s, -1)
    else:
        s[groups[:, None] == groups[None, :]] = -1.0        # own family (and self) excluded
    return np.sort(s.max(1))


def _pct(ref_sorted: np.ndarray, x: float) -> float:
    return float(np.searchsorted(ref_sorted, x) / len(ref_sorted))


def load_tier_cut() -> tuple[float | None, str]:
    """-> (homology cut for tier 1, provenance). None when models/tier_threshold.py has not been run;
    the homology condition is then not evaluated and every record says so."""
    p = OUTPUT_DIR / "tier_threshold.json"
    if not p.exists():
        return None, "missing (run `python -m models.tier_threshold`)"
    d = json.loads(p.read_text())
    cut = d.get("selected_cut")
    if cut is None:
        return None, f"no admissible cut: {d.get('recommendation', 'homology condition dropped')}"
    return float(cut), (f"cross-validated, decile {d.get('selected_decile')}, "
                        f"out-of-fold hit {d.get('scan', [{}])[-1].get('hit_above', float('nan')):.3f} above "
                        f"the cut (tier_threshold.json)")


def batch_fuse(store: dict, axis_probs: dict[str, np.ndarray], dl_uncertainty: np.ndarray,
               conformal_sets: np.ndarray) -> list[dict]:
    """axis_probs: {'dl': (N,C), 'maml': (N,C), 'ml': (N,C), 'lr': (N,C), 'expr': (N,C) optional} over store['orphan_idx']."""
    axes = list(axis_probs)
    weights, from_cv = load_weights(axes)
    # Mean-pooled ESM vectors share a large common component (raw cosine 0.9+ for almost any pair), so the
    # similarity used for neighbours/tiers is computed on vectors centred and scaled with the labelled set.
    mu, sd = store["no_embs"].mean(0, keepdims=True), store["no_embs"].std(0, keepdims=True) + 1e-6

    def _z(a):
        z = (a - mu) / sd
        return z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-9)
    lab_z = _z(store["no_embs"])
    ref_sorted = nn_similarity_percentiles(lab_z, store.get("groups"))
    cut, cut_src = load_tier_cut()
    print(f"[fusion] tier-1 homology cut: {'not evaluated' if cut is None else f'{cut:.3f}'}  ({cut_src})")
    e_ref = lab_z
    out = []
    for r, gi in enumerate(store["orphan_idx"]):
        name = store["names"][gi]
        base = {"orphan_idx": r, "global_idx": int(gi), "entry_name": name, "uniprot_id": store["uniprot"][gi],
                "gene": store["genes"][gi], "label_provenance": store["provenance"]}
        if store["is_pseudogene"][gi]:
            out.append({**base, "status": "not_predictable", "tier": None, "route": "none",
                        "reason": PSEUDOGENES.get(name, "flagged pseudogene"), "confidence": 0.0,
                        "conformal_set": "{}", "models_agree": False,
                        "dl_output": {"pred_class": "n/a", "uncertainty": 0.0},
                        "ml_output": {"pred_class": "n/a", "confidence": 0.0, "nearest_neighbor": "",
                                      "neighbor_sim": 0.0}})
            continue
        probs = {a: axis_probs[a][r] for a in axes}
        fused = sum(weights[a] * probs[a] for a in axes)
        fused = fused / fused.sum()
        top = int(fused.argmax())
        votes = {a: int(probs[a].argmax()) for a in axes}
        sup_axes = [a for a in axes if a in ("dl", "lr", "maml", "ml")]
        n_sup = sum(votes[a] == top for a in sup_axes)             # supervised axes voting for the fused class
        all_sup_agree = n_sup == len(sup_axes)
        cset = np.flatnonzero(conformal_sets[r])
        sims = e_ref @ _z(store["emb"][gi][None, :])[0]
        j = int(sims.argmax())
        pct = _pct(ref_sorted, float(sims[j]))
        # Homology condition: an absolute, cross-validated cut on the SAME quantity computed here
        # (models/tier_threshold.py). The old rule asked for the top quartile of a family-inclusive
        # labelled distribution, which no orphan could reach. With the cut missing the condition is
        # not evaluated and `homology_ok` records that, rather than silently failing every receptor.
        hom_ok = True if cut is None else bool(float(sims[j]) >= cut)
        if all_sup_agree and len(cset) == 1 and cset[0] == top and hom_ok:
            tier = 1
        elif n_sup >= max(3, len(sup_axes) - 1):                    # at least 3 of the 4 supervised axes agree
            tier = 2
        else:
            tier = 3
        conf = float(fused.max())
        out.append({
            **base, "status": "predicted", "tier": tier,
            "orphan_embedding": store["emb"][gi],
            "fused_probs": {IDX_TO_CLASS[i]: round(float(p), 4) for i, p in enumerate(fused)},
            "predicted_class": IDX_TO_CLASS[top], "confidence": round(conf, 4),
            "weights": weights, "weights_from_cv": from_cv, "axis_votes": {a: IDX_TO_CLASS[v] for a, v in votes.items()},
            "conformal_set": "{" + ", ".join(IDX_TO_CLASS[int(c)] for c in cset) + "}" if len(cset) else "{} (outside calibrated domain)",
            "models_agree": bool(all_sup_agree),
            "dl_output": {"pred_class": IDX_TO_CLASS[votes["dl"]] if "dl" in votes else "n/a",
                          "uncertainty": float(dl_uncertainty[r])},
            "ml_output": {"pred_class": IDX_TO_CLASS[votes["ml"]] if "ml" in votes else "n/a",
                          "confidence": float(probs["ml"].max()) if "ml" in probs else 0.0,
                          "nearest_neighbor": store["no_names"][j], "neighbor_sim": float(sims[j]),
                          "neighbor_sim_percentile": round(pct, 3),
                          "homology_cut": cut, "homology_ok": hom_ok,
                          "homology_cut_source": cut_src},
            "route": "fast" if conf >= CONFIDENCE_HIGH_THRESHOLD else "deep",
        })
    n_pred = sum(p["status"] == "predicted" for p in out)
    print(f"[fusion] {n_pred} predicted, {len(out) - n_pred} not predictable; axes={axes}; "
          f"weights {'from CV' if from_cv else 'UNIFORM (no CV weights file)'}")
    return out
