"""
models/operating_points.py - the two false-positive budgets side by side, with intervals.

    python -m models.operating_points        -> outputs/operating_points.json

Major 5 asks for three things, and all three are reporting rather than new experiments.

ONE. The budget 0.10 was declared before any calibration was measured; 0.20 was chosen after seeing
both the cross-validated sweep and its effect on the 75-orphan deliverable, so it is a tuned
operating point and must be presented as one. Disclosure is not validation, so the two are given as
columns of one table rather than as a sweep with a chosen point, and the rows that make the choice
arguable - orphans flagged, mean families per receptor, assays implied - are in the table rather
than in the prose.

TWO. Family-grouped bootstrap intervals for AUROC, average precision, Brier and the calibration
change, for all four families. The resampling unit is the cross-validation group, not the receptor,
which is the same unit the folds respect; resampling receptors would break the dependence the
grouping exists to handle and give intervals that are too narrow. G12/13 has 34 positives, so its
intervals are wide - that is the point of reporting them, not an embarrassment.

The calibration change is measured on the NESTED scores, not on the isotonic map fitted to all the
out-of-fold scores: measuring a map on the scores it was fitted to is optimistic, and the nested
procedure (models/family_calibration.nested_calibration) is what the manuscript already quotes. The
nested scores are computed once and the bootstrap then resamples groups over those fixed scores, so
what the interval covers is the sampling uncertainty of the metric, not of the fitting - the same
thing the AUROC and AP intervals cover.

THREE. The permutation unit, which the manuscript never states and which differs between two
quantities it reports:

  per-family AUROC null (Table 1's `null` column)   models/multilabel.py permutes the family's own
      binary label vector across receptors. The family's prevalence is preserved exactly; each
      receptor's number of couplings is destroyed.
  top-1 / macro-F1 null                             models/evaluation.py permutes whole label ROWS
      across receptors, so both each receptor's coupling count and each family's prevalence survive.

These are different nulls and a reader is entitled to know which one a given 95th percentile came
from. Nothing here changes either; the difference is recorded so it can be stated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import GPROTEIN_CLASSES, OUTPUT_DIR, FAMILY_FLAG_MAX_FPR

OUT = OUTPUT_DIR / "operating_points.json"
FROZEN = OUTPUT_DIR / "frozen" / "predictions.csv"
BUDGETS = ("0.1", "0.2")
N_BOOT = 2000
SEED = 0


# ── metrics ───────────────────────────────────────────────────────────────────

def _ece(p: np.ndarray, y: np.ndarray, n_bins: int = 5) -> float:
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def _metrics(raw: np.ndarray, cal: np.ndarray, y: np.ndarray) -> dict | None:
    """None when a resample has only one class, which no metric here is defined on."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    if y.sum() < 2 or (1 - y).sum() < 2:
        return None
    return {"auroc": float(roc_auc_score(y, raw)), "ap": float(average_precision_score(y, raw)),
            "brier_raw": float(np.mean((raw - y) ** 2)),
            "brier_cal": float(np.mean((cal - y) ** 2)),
            "brier_change": float(np.mean((cal - y) ** 2) - np.mean((raw - y) ** 2)),
            "ece_raw": _ece(raw, y), "ece_cal": _ece(cal, y),
            "ece_change": _ece(cal, y) - _ece(raw, y)}


def group_bootstrap(raw, cal, P, groups, n_boot=N_BOOT, seed=SEED) -> dict:
    """Resample whole cross-validation groups with replacement. -> {family: {metric: [point, lo, hi]}}"""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    out = {}
    for c, fam in enumerate(GPROTEIN_CLASSES):
        point = _metrics(raw[:, c], cal[:, c], (P[:, c] > 0).astype(float))
        if point is None:
            continue
        draws = {k: [] for k in point}
        for _ in range(n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by_group[g] for g in pick])
            m = _metrics(raw[idx, c], cal[idx, c], (P[idx, c] > 0).astype(float))
            if m is None:
                continue
            for k, v in m.items():
                draws[k].append(v)
        out[fam] = {k: [point[k], float(np.percentile(draws[k], 2.5)),
                        float(np.percentile(draws[k], 97.5))] for k in point}
        out[fam]["n_pos"] = int((P[:, c] > 0).sum())
        out[fam]["n_boot_used"] = len(draws["auroc"])
    return out


# ── the two budgets ───────────────────────────────────────────────────────────

def budget_table(cal: np.ndarray, P: np.ndarray) -> dict:
    """Both budgets as columns, every row the choice actually turns on."""
    import csv
    from sklearn.metrics import roc_curve
    orph = list(csv.DictReader(FROZEN.open(encoding="utf-8"))) if FROZEN.exists() else []
    n_orph = len({r["entry_name"] for r in orph}) if orph else 0
    out = {}
    for b in BUDGETS:
        budget = float(b)
        col, flagged_per_rec = {}, {}
        for c, fam in enumerate(GPROTEIN_CLASSES):
            y = P[:, c] > 0
            fpr, tpr, thr = roc_curve(y, cal[:, c])
            ok = np.flatnonzero(fpr <= budget)
            k = int(ok[np.argmax(tpr[ok])])
            t = float(thr[k])
            pred = cal[:, c] >= t
            prec = float((pred & y).sum() / max(pred.sum(), 1))
            n_flag_orph = sum(1 for r in orph if r["family"] == fam and float(r["score"]) >= t)
            for r in orph:
                if r["family"] == fam and float(r["score"]) >= t:
                    flagged_per_rec[r["entry_name"]] = flagged_per_rec.get(r["entry_name"], 0) + 1
            col[fam] = {"threshold": t, "tpr": float(tpr[k]), "fpr": float(fpr[k]),
                        "precision": prec, "enrichment": prec / float(y.mean()),
                        "n_flagged_labelled": int(pred.sum()), "n_flagged_orphan": n_flag_orph}
        total = sum(v["n_flagged_orphan"] for v in col.values())
        out[b] = {"families": col, "status": "prespecified" if b == "0.1" else "exploratory",
                  "assays_for_orphans": total, "complete_panel": 4 * n_orph,
                  "mean_families_per_orphan": total / n_orph if n_orph else None,
                  "orphans_unflagged": n_orph - len(flagged_per_rec) if n_orph else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Two FPR budgets side by side, with grouped intervals.")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()

    import joblib
    z = np.load(OUTPUT_DIR / "oof_axes.npz")
    P, groups, raw = z["P"], z["groups"], z["oof_fam"]
    heads = joblib.load(Path(__file__).parent / "checkpoints" / "family_heads.pkl")
    cal = raw.copy()
    for c, iso in heads.calibrators.items():
        cal[:, c] = iso.predict(raw[:, c])

    print("[nested] recomputing the honest 'after calibration' scores "
          "(5 outer folds, each with an inner CV)")
    from models.family_calibration import nested_calibration
    n_raw, n_cal, n_P = nested_calibration(groups)
    # nested_calibration drops nothing here, but it may: align the grouping to what it returned
    n_groups = groups if len(n_raw) == len(groups) else groups[:len(n_raw)]

    print(f"[boot] {a.n_boot} family-grouped resamples over {len(np.unique(groups))} groups")
    res = {
        "n_receptors": int(len(P)),
        "n_groups": int(len(np.unique(groups))),
        "resampling_unit": "cross-validation group (GPCRdb family, merged by single-linkage "
                           "clustering of centred ESM cosines at 0.80)",
        "discrimination": group_bootstrap(raw, cal, P, groups, a.n_boot),
        "calibration_nested": group_bootstrap(n_raw, n_cal, n_P, n_groups, a.n_boot),
        "budgets": budget_table(cal, P),
        "permutation_unit": {
            "per_family_auroc_null": "the family's own binary label vector is permuted across "
                                     "receptors (models/multilabel.py), so the family's prevalence "
                                     "is preserved and each receptor's number of couplings is not",
            "top1_macro_f1_null": "whole label rows are permuted across receptors "
                                  "(models/evaluation.py), so both each receptor's coupling count "
                                  "and each family's prevalence are preserved",
        },
        "budget_in_use": FAMILY_FLAG_MAX_FPR,
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"-> {OUT}")

    print()
    print("discrimination, family-grouped bootstrap [95 %]")
    print(f"{'family':8s}{'n pos':>6}{'AUROC':>22}{'AP':>22}")
    for fam, d in res["discrimination"].items():
        a_, ap_ = d["auroc"], d["ap"]
        print(f"{fam:8s}{d['n_pos']:>6}"
              f"{f'{a_[0]:.3f} [{a_[1]:.3f}, {a_[2]:.3f}]':>22}"
              f"{f'{ap_[0]:.3f} [{ap_[1]:.3f}, {ap_[2]:.3f}]':>22}")
    print()
    print("calibration change, nested, family-grouped bootstrap [95 %]")
    print(f"{'family':8s}{'Brier change':>26}{'ECE change':>26}")
    for fam, d in res["calibration_nested"].items():
        b, e = d["brier_change"], d["ece_change"]
        print(f"{fam:8s}{f'{b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]':>26}"
              f"{f'{e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]':>26}")
    print()
    for b in BUDGETS:
        d = res["budgets"][b]
        print(f"FPR budget {b} ({d['status']})")
        print(f"  {'family':8s}{'thr':>7}{'TPR':>7}{'FPR':>7}{'prec':>7}{'enrich':>8}"
              f"{'flagged (184)':>15}{'flagged (75)':>14}")
        for fam, v in d["families"].items():
            print(f"  {fam:8s}{v['threshold']:>7.3f}{v['tpr']:>7.3f}{v['fpr']:>7.3f}"
                  f"{v['precision']:>7.3f}{v['enrichment']:>8.2f}"
                  f"{v['n_flagged_labelled']:>15}{v['n_flagged_orphan']:>14}")
        print(f"  -> {d['assays_for_orphans']} assays of {d['complete_panel']}, mean "
              f"{d['mean_families_per_orphan']:.3f} families per orphan, "
              f"{d['orphans_unflagged']} unflagged")

    write_supplement(res)


def write_supplement(res: dict) -> None:
    """The supplementary table, so the two budgets and the intervals are one artefact the
    manuscript quotes rather than numbers retyped into a caption."""
    frozen = OUTPUT_DIR / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    L = ["## a  The two false-positive budgets", "",
         "metric | " + " | ".join(f"{f} ({b})" for b in BUDGETS for f in GPROTEIN_CLASSES),
         " | ".join(["---"] * (1 + 2 * len(GPROTEIN_CLASSES)))]
    rows = [("threshold", "threshold", "{:.3f}"), ("TPR", "tpr", "{:.3f}"),
            ("FPR", "fpr", "{:.3f}"), ("precision", "precision", "{:.3f}"),
            ("enrichment", "enrichment", "{:.2f}"),
            ("labeled receptors flagged", "n_flagged_labelled", "{:d}"),
            ("orphans flagged", "n_flagged_orphan", "{:d}")]
    for label, key, fmt in rows:
        L.append(label + " | " + " | ".join(
            fmt.format(res["budgets"][b]["families"][f][key])
            for b in BUDGETS for f in GPROTEIN_CLASSES))
    L += ["", "budget | status | mean families per orphan | assays for the 75 orphans | orphans unflagged",
          " | ".join(["---"] * 5)]
    for b in BUDGETS:
        d = res["budgets"][b]
        L.append(f"{b} | {d['status']} | {d['mean_families_per_orphan']:.3f} | "
                 f"{d['assays_for_orphans']} of {d['complete_panel']} | {d['orphans_unflagged']}")
    L += ["", "## b  Family-grouped bootstrap intervals", "",
          "family | n pos | AUROC [95 %] | AP [95 %] | Brier change [95 %] | ECE change [95 %]",
          " | ".join(["---"] * 6)]
    for f in GPROTEIN_CLASSES:
        d, c = res["discrimination"][f], res["calibration_nested"][f]
        L.append("{} | {} | {:.3f} [{:.3f}, {:.3f}] | {:.3f} [{:.3f}, {:.3f}] | "
                 "{:+.3f} [{:+.3f}, {:+.3f}] | {:+.3f} [{:+.3f}, {:+.3f}]".format(
                     f, d["n_pos"], *d["auroc"], *d["ap"], *c["brier_change"], *c["ece_change"]))
    cap = (
        "Supplementary Table S13 | The two false-positive budgets, and how precisely each "
        "per-family quantity is estimated. (a) Both budgets as columns rather than a sweep with a "
        "chosen point. 0.10 was declared before any calibration was measured; 0.20 was chosen "
        "after seeing the cross-validated sweep and its effect on the 75-orphan deliverable, so it "
        "is a tuned operating point and is labelled exploratory. The last rows are what makes the "
        "choice arguable rather than arbitrary: at 0.10 the Gq/11 flag fires for one orphan of 75 "
        "and 31 orphans receive no panel at all, against 11 at 0.20. (b) Family-grouped bootstrap "
        f"over {res['n_groups']} cross-validation groups, resampling whole groups rather than "
        "receptors, since receptor-level resampling would break the dependence the grouping exists "
        "to handle. The calibration change is measured on the nested scores, not on the isotonic "
        "map fitted to the scores it is then scored on. G12/13 has 34 positives and its intervals "
        "are correspondingly wide. Read against the permutation nulls in Table 1, only Gs has an "
        "AUROC interval that lies wholly above its own null; the point estimates of all four "
        "exceed it.")
    (frozen / "supp_operating_points.md").write_text(
        chr(10).join(L) + chr(10) + chr(10) + cap + chr(10), encoding="utf-8")
    print(f"-> {frozen / 'supp_operating_points.md'}")


if __name__ == "__main__":
    main()
