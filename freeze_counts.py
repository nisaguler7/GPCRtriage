"""
freeze_counts.py - the one file every count in the paper is aggregated from, and the script that
regenerates Table 1 from it.

    python freeze_counts.py            write outputs/frozen/ and regenerate Table 1
    python freeze_counts.py --check    regenerate and fail if any value moved

Why this exists. Table 1's `flags` column was published as "the number of orphans flagged". It is
not: it is the number of LABELLED receptors flagged out of fold, which is what
family_calibration.json calls `n_flagged`, and all four of its values (59 / 63 / 55 / 38) are wrong
in that same way. The orphan counts are 37 / 20 / 15 / 19. Nothing was miscomputed - two different
quantities were given one name, in a table assembled by hand from several artefacts. The fix is not
a corrected number, it is this file: every count the manuscript quotes is an aggregation of
outputs/frozen/, and nothing recomputes a count independently.

What is read, and what is never recomputed:
  outputs/oof_axes.npz            P (184 x 4 multi-label positives), oof_fam (RAW out-of-fold scores)
  outputs/report_bundle.npz       o_embs (76 x 3840 orphan representations), names/uniprot/genes
  models/checkpoints/family_heads.pkl   the isotonic maps and the full-precision thresholds
  outputs/cv_summary.json         the permutation nulls
  outputs/family_calibration.json the nested ECE, before and after calibration
  outputs/orphan_predictions.json the conformal sets, top-1 and tiers

Precision matters here and is the reason the orphan scores are rebuilt from the embeddings rather
than read from orphan_predictions.csv. predict_orphans.py writes the scores rounded to 4 decimals
but computes the flags at full precision, and the thresholds are read off the CALIBRATED out-of-fold
scores - so each threshold is itself an isotonic plateau value and receptors on that plateau score
exactly equal to it. 18 of the 91 orphan flags are such exact ties. Recomputing a flag from the
rounded score drops 8 of the 19 G12/13 flags. The frozen file carries full precision and a
`boundary` column, so this cannot happen silently again.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import GPROTEIN_CLASSES, FAMILY_FLAG_MAX_FPR, OUTPUT_DIR

FROZEN = OUTPUT_DIR / "frozen"

# Table 1 and the Results as published. --check compares against these, so a value that moves is a
# build failure rather than something a reviewer finds. The `flags` entries are the LABELLED counts,
# deliberately recorded under the name the artefact uses for them.
PUBLISHED = {
    "Gs":     {"n_pos": 57,  "auroc": 0.810, "null": 0.572, "ap": 0.715, "thresh": 0.42,
               "tpr": 0.667, "fpr": 0.165, "prec": 0.644, "enrich": 2.08,
               "n_flagged_labelled": 59, "n_flagged_orphan": 37, "ece_raw": 0.161, "ece_cal": 0.080},
    "Gi/o":   {"n_pos": 137, "auroc": 0.674, "null": 0.589, "ap": 0.850, "thresh": 0.80,
               "tpr": 0.409, "fpr": 0.149, "prec": 0.889, "enrich": 1.19,
               "n_flagged_labelled": 63, "n_flagged_orphan": 20, "ece_raw": 0.209, "ece_cal": 0.065},
    "Gq/11":  {"n_pos": 116, "auroc": 0.648, "null": 0.575, "ap": 0.751, "thresh": 0.71,
               "tpr": 0.379, "fpr": 0.162, "prec": 0.800, "enrich": 1.27,
               "n_flagged_labelled": 55, "n_flagged_orphan": 15, "ece_raw": 0.248, "ece_cal": 0.075},
    "G12/13": {"n_pos": 34,  "auroc": 0.706, "null": 0.584, "ap": 0.429, "thresh": 0.35,
               "tpr": 0.500, "fpr": 0.140, "prec": 0.447, "enrich": 2.42,
               "n_flagged_labelled": 38, "n_flagged_orphan": 19, "ece_raw": 0.135, "ece_cal": 0.025},
}
N_LABELLED, N_ORPHAN = 184, 75


def _heads():
    from models.multilabel import FamilyHeads
    return FamilyHeads.load()


def labelled_table(heads) -> pd.DataFrame:
    """One row per labelled receptor x family, 184 x 4. The raw out-of-fold score is what every
    AUROC and AP in the paper is computed from; the calibrated score is what the threshold applies
    to. Both are kept, because quoting the calibrated AUROC would be wrong - isotonic is monotone
    and so preserves the ranking, but its plateaus shift the tie handling in roc_auc_score."""
    z = np.load(OUTPUT_DIR / "oof_axes.npz")
    P, raw = z["P"], z["oof_fam"]
    meta = json.loads(str(np.load(OUTPUT_DIR / "report_bundle.npz", allow_pickle=True)["meta"]))
    lab = meta["no_names"]
    by_name = {n: i for i, n in enumerate(meta["names"])}
    cal = raw.copy()
    for c, iso in heads.calibrators.items():
        cal[:, c] = iso.predict(raw[:, c])
    rows = []
    for r, name in enumerate(lab):
        g = by_name[name]
        for c, fam in enumerate(GPROTEIN_CLASSES):
            t = heads.thresholds.get(c)
            rows.append({
                "entry_name": name, "uniprot_id": meta["uniprot"][g], "gene": meta["genes"][g],
                "family": fam, "coupled": int(P[r, c] > 0),
                "oof_raw": float(raw[r, c]), "oof_calibrated": float(cal[r, c]),
                "threshold": float(t) if t is not None else np.nan,
                "flagged": int(t is not None and cal[r, c] >= t),
                "boundary": int(t is not None and cal[r, c] == t),
            })
    return pd.DataFrame(rows)


def orphan_table(heads) -> pd.DataFrame:
    """One row per orphan x family, 75 x 4. THE frozen file: every orphan count in the paper is an
    aggregation of this. Scores are rebuilt from the stored representations at full precision, which
    reproduces predict_orphans.py's family_candidates exactly for all 75 receptors; the conformal
    set, the top-1 and the tier are read from the prediction record and never recomputed."""
    z = np.load(OUTPUT_DIR / "report_bundle.npz", allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    lab = set(meta["no_names"])
    orph = [n for n in meta["names"] if n not in lab]          # 76, including the pseudogene
    fam_p = heads.predict_proba(z["o_embs"])
    recs = {r["entry_name"]: r
            for r in json.loads((OUTPUT_DIR / "orphan_predictions.json").read_text(encoding="utf-8"))}
    rows = []
    for i, name in enumerate(orph):
        rec = recs.get(name)
        if rec is None or rec.get("status") != "predicted":
            continue                                            # gpr79_human, the IUPHAR pseudogene
        cset = {s.strip() for s in rec["conformal_set"].strip("{} ").split(",") if s.strip()}
        for c, fam in enumerate(GPROTEIN_CLASSES):
            t = heads.thresholds.get(c)
            s = float(fam_p[i, c])
            rows.append({
                "entry_name": name, "uniprot_id": rec["uniprot_id"], "gene": rec["gene"],
                "family": fam, "score": s,
                "threshold": float(t) if t is not None else np.nan,
                "flagged": int(t is not None and s >= t),
                "boundary": int(t is not None and s == t),
                "in_conformal_set": int(fam in cset),
                "is_top1": int(rec.get("predicted_class") == fam),
                "tier": rec["tier"],
            })
    return pd.DataFrame(rows)


def table1(lab: pd.DataFrame, orph: pd.DataFrame) -> tuple[str, dict]:
    """Regenerate Table 1 from the two frozen files alone. -> (markdown, the counts as a dict)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    cv = json.loads((OUTPUT_DIR / "cv_summary.json").read_text(encoding="utf-8"))["multilabel"]["families"]
    nested = json.loads((OUTPUT_DIR / "family_calibration.json").read_text(encoding="utf-8"))["nested"]["families"]
    head = ("family | n pos | prev. | AUROC | null | AP | thresh. | TPR | FPR | prec. | enrich. | "
            "flags (labelled, OOF) | flags (orphan) | ECE raw / cal.")
    lines = [head, " | ".join(["---"] * 14)]
    counts = {}
    for fam in GPROTEIN_CLASSES:
        d = lab[lab.family == fam]
        o = orph[orph.family == fam]
        y = d.coupled.to_numpy().astype(bool)
        t = float(d.threshold.iloc[0])
        fl = d.flagged.to_numpy().astype(bool)
        tp, fp, n_fl = int((fl & y).sum()), int((fl & ~y).sum()), int(fl.sum())
        prec, prev = tp / n_fl, y.mean()
        m = {
            "n_pos": int(y.sum()), "prev": float(prev),
            "auroc": float(roc_auc_score(y, d.oof_raw)), "null": float(cv[fam]["auroc_null95"]),
            "ap": float(average_precision_score(y, d.oof_raw)), "thresh": t,
            "tpr": tp / int(y.sum()), "fpr": fp / int((~y).sum()), "prec": prec,
            "enrich": prec / float(prev),
            "n_flagged_labelled": n_fl, "n_flagged_orphan": int(o.flagged.sum()),
            "n_boundary_orphan": int(o.boundary.sum()),
            "ece_raw": float(nested[fam]["raw"]["ece"]),
            "ece_cal": float(nested[fam]["calibrated"]["ece"]),
        }
        counts[fam] = m
        lines.append(f"{fam} | {m['n_pos']} | {m['prev']:.3f} | {m['auroc']:.3f} | {m['null']:.3f} | "
                     f"{m['ap']:.3f} | {m['thresh']:.2f} | {m['tpr']:.3f} | {m['fpr']:.3f} | "
                     f"{m['prec']:.3f} | {m['enrich']:.2f} | {m['n_flagged_labelled']} | "
                     f"{m['n_flagged_orphan']} | {m['ece_raw']:.3f} / {m['ece_cal']:.3f}")
    # How many families each labelled receptor carries, under the two definitions the paper quotes.
    # They differ - 107 against 29 - because a positive here is a GtoPdb primary OR secondary
    # annotation OR the experimental tier, while the Results paragraph counts primary alone. Saying
    # one number without the other is what made the manuscript look inconsistent with itself.
    per_lab = lab[lab.coupled.astype(bool)].groupby("entry_name").family.nunique()
    cw = FROZEN / "crosswalk.csv"
    n_multi_primary = None
    if cw.exists():
        x = pd.read_csv(cw, dtype=str).fillna("")
        x = x[x.assignment_reason == "labelled"]
        n_multi_primary = int((x.workbook_primary.map(
            lambda s: len({v for v in s.split("|") if v.strip()})) > 1).sum())

    per_rec = orph.groupby("entry_name").flagged.sum()
    totals = {
        "label_pairs": int(sum(m["n_pos"] for m in counts.values())),
        "multi_family_labelled": int((per_lab > 1).sum()),
        "multi_primary_labelled": n_multi_primary,
        "n_labelled": int(lab.entry_name.nunique()), "n_orphan": int(orph.entry_name.nunique()),
        "flags_labelled_total": int(lab.flagged.sum()), "flags_orphan_total": int(orph.flagged.sum()),
        "mean_families_per_orphan": float(per_rec.mean()),
        "orphans_unflagged": int((per_rec == 0).sum()),
        "boundary_flags_orphan": int(orph.boundary.sum()),
        "complete_panel_assays": 4 * int(orph.entry_name.nunique()),
        "mean_conformal_set_size": float(orph.groupby("entry_name").in_conformal_set.sum().mean()),
        "fpr_budget": FAMILY_FLAG_MAX_FPR,
    }
    totals["assay_reduction_pct"] = 100.0 * (
        1 - totals["flags_orphan_total"] / totals["complete_panel_assays"])
    return "\n".join(lines), {"families": counts, "totals": totals}


def caption(c: dict) -> str:
    t, f = c["totals"], c["families"]
    orph = ", ".join(str(f[k]["n_flagged_orphan"]) for k in GPROTEIN_CLASSES)
    return (
        "Table 1 | Per-family discrimination, calibration and the operating point in use. Columns, in "
        "order: positives, prevalence, AUROC, the 95th percentile of the permutation null, average "
        "precision, the flag threshold, true- and false-positive rate at it, precision, enrichment over "
        "the base rate, the number of LABELLED receptors flagged out of fold at that threshold, the "
        f"number of the {t['n_orphan']} orphans flagged, and expected calibration error before and after "
        f"isotonic calibration. Out-of-fold, family-grouped cross-validation on {t['n_labelled']} labelled "
        f"receptors. Thresholds are chosen per family under a {t['fpr_budget']:.2f} false-positive budget. "
        "The calibrated scores are comparable across families as probabilities; the thresholds are not, "
        "because each is set by its family's prevalence and by the false-positive budget. Precision and "
        "enrichment are adjacent so that neither is quoted without the other. ECE is from the nested run. "
        "“n pos” counts every receptor for which the family is a positive in the label matrix the heads "
        "are trained on: a GtoPdb primary or secondary annotation, or detection by at least two "
        f"independent laboratories in the experimental tier. The four columns sum to {t['label_pairs']} "
        f"receptor-family pairs, and {t['multi_family_labelled']} of the {t['n_labelled']} receptors "
        "carry more than one family under this definition. It is not the primary-only count quoted in "
        + (f"the text, where {t['multi_primary_labelled']} receptors carry more than one primary "
           "coupling. " if t.get("multi_primary_labelled") is not None else "the text. ") +
        "The two flag columns are different quantities on different cohorts and were "
        f"previously published under one name. Orphan flags are {orph} for Gs, Gi/o, Gq/11 and G12/13 "
        f"respectively, {t['flags_orphan_total']} in all, a mean of {t['mean_families_per_orphan']:.2f} "
        f"families per receptor, with {t['orphans_unflagged']} orphans unflagged. Thresholds are read off "
        "the calibrated out-of-fold scores, so a threshold coincides with an isotonic plateau value and "
        f"receptors on that plateau are flagged under a non-strict comparison: {t['boundary_flags_orphan']} "
        f"of the {t['flags_orphan_total']} orphan flags are such boundary cases. Every value in this table "
        "is an aggregation of outputs/frozen/, regenerated by freeze_counts.py."
    )


def check(c: dict) -> int:
    """Compare every regenerated value against what the manuscript published. -> failure count."""
    bad = 0
    for fam, pub in PUBLISHED.items():
        got = c["families"][fam]
        for k, want in pub.items():
            have = got[k]
            # Compare at the precision the table prints: the thresholds are quoted to two decimals
            # and are full-precision isotonic plateau values underneath, so comparing the stored
            # value against 0.42 would fail on a table that is in fact correct.
            tol = 0 if isinstance(want, int) else (5e-3 if k == "enrich" else 5e-4)
            if k == "thresh":
                have, tol = round(have, 2), 0
            if abs(have - want) > tol:
                print(f"  FAIL {fam:7s} {k:20s} published {want}  regenerated {have}")
                bad += 1
    t = c["totals"]
    for k, want in (("n_labelled", N_LABELLED), ("n_orphan", N_ORPHAN),
                    ("flags_orphan_total", 91), ("orphans_unflagged", 11),
                    ("boundary_flags_orphan", 18)):
        if t[k] != want:
            print(f"  FAIL totals  {k:20s} expected {want}  regenerated {t[k]}")
            bad += 1
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description="Freeze the receptor x family counts and regenerate Table 1.")
    ap.add_argument("--check", action="store_true", help="fail if any regenerated value moved")
    args = ap.parse_args()

    FROZEN.mkdir(parents=True, exist_ok=True)
    heads = _heads()
    lab, orph = labelled_table(heads), orphan_table(heads)
    md, counts = table1(lab, orph)

    lab.to_csv(FROZEN / "labelled_oof.csv", index=False)
    orph.to_csv(FROZEN / "predictions.csv", index=False)
    (FROZEN / "table1.md").write_text(md + "\n\n" + caption(counts) + "\n", encoding="utf-8")
    (FROZEN / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")

    print(f"-> {FROZEN / 'labelled_oof.csv'}   {len(lab)} rows "
          f"({lab.entry_name.nunique()} receptors x {lab.family.nunique()} families)")
    print(f"-> {FROZEN / 'predictions.csv'}    {len(orph)} rows "
          f"({orph.entry_name.nunique()} orphans x {orph.family.nunique()} families)")
    print(f"-> {FROZEN / 'table1.md'}")
    print(f"-> {FROZEN / 'counts.json'}")
    print()
    print(md)
    t = counts["totals"]
    print()
    print(f"orphan panel: {t['flags_orphan_total']} assays against {t['complete_panel_assays']} for a "
          f"complete four-family panel ({t['assay_reduction_pct']:.1f} % fewer), mean "
          f"{t['mean_families_per_orphan']:.3f} families per receptor, {t['orphans_unflagged']} unflagged, "
          f"{t['boundary_flags_orphan']} flags exactly on their threshold")
    print(f"labelled, out of fold: {t['flags_labelled_total']} flagged receptor-family pairs "
          f"(this is the column Table 1 published as orphan counts)")

    if args.check:
        print()
        bad = check(counts)
        if bad:
            raise SystemExit(f"{bad} value(s) disagree with the published table")
        print("check: every regenerated value matches the published table")


if __name__ == "__main__":
    main()
