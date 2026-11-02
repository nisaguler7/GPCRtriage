"""
evaluate_retrospective.py - time-split validation: train on a PAST label snapshot, score on the
receptors whose coupling was curated only afterwards.

!! THIS TEST IS NOT POSSIBLE WITH GtoPdb DATA. Measured, not assumed - do not repeat the search. !!

    GPCRdb keeps its data in a public git repository, so archived coupling files are recoverable:
      github.com/protwis/gpcrdb_data (blobless clone: --filter=blob:none --no-checkout, ~1.4 MB)
        g_protein_data/160512_Gprotein_crossclass.csv     2016-05
        g_protein_data/171001_Gprotein_crossclass.csv     2017-10-05  b375020
        g_protein_data/190401_iuphar_coupling_data.csv    2019-04-04  706b30b   <- removed in ea1a855
        g_protein_data/200416_iuphar_coupling_data.csv    2020-04-16
        g_protein_data/GPCR-G_protein_couplings.xlsx      2021-09-01 onwards    ea1a855
    The 2019 and 2020 CSVs are ideal in form: EntryName already matches our entry_name, and
    PrimaryTransducer/SecondaryTransducer are the free-text GtoPdb strings that
    data.fetch_verified_labels.map_transduction already parses, so no new mapping is needed.

    But against the 2019-04-04 snapshot (and identically against 2020-04-16):
        known Class A, non-orphan, mappable primary, THEN : 185
        labelled today                                    : 184
        BLIND SET (labelled today, unknown then)          : 0
        primary coupling changed, compared as SETS         : 0 / 184
    GtoPdb's Class A primary coupling annotation has not moved in seven and a half years. The blind
    set is empty for every available snapshot, so there is nothing to score. Note the labels must be
    compared as sets: 'Gq/11|Gi/o' -> 'Gi/o|Gq/11' is a reordering, and comparing strings makes 29
    receptors look like they changed when none did. Entry names also need care across that span -
    GPCRdb used gp101_human where we use gpr101_human.

    Two consequences worth reporting rather than hiding:
      * the labels are not a moving target, so these results will not drift with the source version,
        and the label-churn check below (the ChEMBL v21/v27/v35 analogue) has nothing to report;
      * there is correspondingly no "future" data from this source to validate against.
    evaluate_orphan_gtopdb.py took over the purpose instead: GtoPdb annotates a primary coupling for
    17 of our orphans, which are excluded from training and therefore held out already - no snapshot
    required. The script below is kept for a future source whose labels DO grow.

    python evaluate_retrospective.py                       # auto-discovers data/label_snapshot_*.csv
    python evaluate_retrospective.py --snapshot data/label_snapshot_2018.csv
    python evaluate_retrospective.py --axis lr|ml          # logistic axis (default) or XGBoost+homology

Why this and not cross-validation
  Grouped CV splits the SAME label set, so "could this have leaked?" never fully goes away. Here the
  model is fitted on labels that existed at the snapshot date and scored on receptors that were not
  labelled then - the answer could not have been in the training data, because nobody had it yet.
  This is the design that made the GPCR-CoINPocket retrospective check convincing (So et al. 2026,
  bioRxiv preprint, doi:10.64898/2026.05.02.720972: a pre-2018 model placed GPR182/ACKR5 in the
  chemokine cluster and GPR25 next to XCR1, both confirmed by later deorphanization).

What the blind set is, exactly
  blind = receptors labelled in data/verified_coupling_labels.csv but ABSENT from the snapshot.
  Training labels are the SNAPSHOT's values, not today's, so a coupling that was later revised does
  not leak backwards.
  Caveat that must stay in the write-up: "absent from the snapshot" means the label was not in that
  release. That is only equivalent to "was an orphan then" if the snapshot is a COMPLETE release of
  the same source as the current file. A hand-trimmed snapshot makes this number meaningless, so the
  script records the snapshot's own row count, date and source and refuses a snapshot that fails the
  normal label validation.

Also reported
  * the blind set split by distance to the then-known receptors (models/evaluation.py strata): a
    blind receptor with no close relative in the snapshot is the hardest and most honest case.
  * label churn: receptors present in BOTH whose primary coupling changed between the snapshot and
    today - the label-version robustness check (the ChEMBL v21/v27/v35 analogue in the same paper).

Outputs: outputs/retrospective.csv, outputs/retrospective.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_DIR, OUTPUT_DIR, GPROTEIN_CLASSES

SNAPSHOT_GLOB = "label_snapshot_*.csv"
HOWTO = f"""
No past label snapshot found (looked for data/{SNAPSHOT_GLOB}).

A snapshot is an archived release of the SAME source the current labels come from, saved with the
schema of data/verified_coupling_labels.csv (data/label_store.py documents it and validates it):

    entry_name, uniprot_id, gene_symbol, family, primary, secondary, source, source_url, retrieved

To make one:
  1. Fetch an archived GtoPdb / GproteinDb release (the current file's 'via' column names the file it
     was built from; GtoPdb publishes versioned downloads, and GPCRdb keeps dated GproteinDb files).
     Pick a release old enough that receptors have been deorphanized since - several years back.
  2. Convert it with the same mapping data/import_gproteindb_xlsx.py applies, so the two files are
     comparable; set 'retrieved' to the RELEASE date, not today.
  3. Save it as data/label_snapshot_<YEAR>.csv and re-run this script.

Do not hand-edit today's file into a "snapshot" by deleting rows: the blind set would then be
receptors you chose, and the result would measure nothing. The script cannot detect that for you -
it is the one thing it has to trust you on.
"""


def load_snapshot(path: Path, names: list[str]) -> pd.DataFrame:
    """Snapshot rows that exist in the feature store, validated like any label file."""
    from data.label_store import validate_labels
    snap = validate_labels(pd.read_csv(path, dtype=str).fillna(""))
    n_all = len(snap)
    snap = snap[snap["entry_name"].isin(names)].drop_duplicates("entry_name").reset_index(drop=True)
    if len(snap) < 30:
        raise SystemExit(f"{path.name}: only {len(snap)} of {n_all} snapshot rows are in the feature "
                         "store; too few to fit anything honest. Is the snapshot from the same source?")
    return snap


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [float("nan"), float("nan")]
    ph, den = k / n, 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(float(c - h), 3), round(float(c + h), 3)]


def label_churn(snap: pd.DataFrame, names: list[str], Ycur: np.ndarray) -> dict:
    """Receptors in both the snapshot and today whose primary coupling set changed."""
    from data.label_store import to_matrices
    pos = {n: i for i, n in enumerate(names)}
    Ysnap, _ = to_matrices(snap)
    rows = []
    for r, name in enumerate(snap["entry_name"]):
        then, now = Ysnap[r] > 0, Ycur[pos[name]] > 0
        if not np.array_equal(then, now):
            rows.append({"entry_name": name,
                         "snapshot": "|".join(c for c, v in zip(GPROTEIN_CLASSES, then) if v) or "-",
                         "today": "|".join(c for c, v in zip(GPROTEIN_CLASSES, now) if v) or "-"})
    return {"n_in_both": int(len(snap)), "n_changed": len(rows),
            "fraction_changed": round(len(rows) / len(snap), 4), "changes": rows[:40]}


def main(a):
    from data.feature_engineering import load_feature_store
    from data.label_store import to_matrices
    from models.evaluation import (metrics, format_per_class, baseline_logreg,
                                   homology_stratified, format_strata)
    from models.similarity import centred_cos

    snaps = sorted(DATA_DIR.glob(SNAPSHOT_GLOB))
    path = Path(a.snapshot) if a.snapshot else (snaps[-1] if snaps else None)
    if path is None or not path.exists():
        raise SystemExit(HOWTO)

    st = load_feature_store()
    names, X, Ycur, Yscur = st["no_names"], st["no_embs"], st["Y"], st["Ys"]
    snap = load_snapshot(path, names)
    snap_date = sorted(snap["retrieved"].unique())[0]

    pos = {n: i for i, n in enumerate(names)}
    tr = np.array([pos[n] for n in snap["entry_name"]])
    in_snap = set(snap["entry_name"])
    blind = np.array([i for i, n in enumerate(names) if n not in in_snap])
    if len(blind) < 5:
        raise SystemExit(f"Only {len(blind)} receptor(s) labelled today but absent from "
                         f"{path.name}. Nothing was curated between the snapshot and now that this "
                         "feature store knows about - use an older snapshot.")

    # train on the snapshot's OWN label values; today's values are used only to score the blind set
    Ytr, _ = to_matrices(snap)
    Ymix = Ycur.copy()
    Ymix[tr] = Ytr

    print(f"[retro] snapshot {path.name}  (retrieved {snap_date}, source "
          f"{'/'.join(sorted(snap['source'].unique()))})")
    print(f"[retro] train on {len(tr)} then-labelled receptors; blind set = {len(blind)} receptors "
          f"labelled only since")
    print("[retro] train-class counts (snapshot values):",
          dict(zip(GPROTEIN_CLASSES, Ytr.sum(0).astype(int).tolist())))

    if a.axis == "ml":
        # groups=None at prediction time, so every snapshot receptor stays a candidate neighbour -
        # the same setting the orphan pipeline uses. A blind receptor whose family was already in the
        # snapshot therefore HAS a close relative; the strata table below shows how much that carried
        # the result.
        from models.ml_model import HomologyXGB
        mdl = HomologyXGB().fit(X[tr], Ytr, st["groups"][tr])
        probs = mdl.predict_proba(X[blind])
    else:
        probs = baseline_logreg(X, Ymix)(tr, blind)

    m = metrics(probs, Ycur[blind], Yscur[blind])
    pred = probs.argmax(1)
    hit = Ycur[blind][np.arange(len(blind)), pred] > 0

    # baselines a "working" model must clear on this very set
    maj = int(Ytr.sum(0).argmax())
    maj_hit = float((Ycur[blind][:, maj] > 0).mean())
    gi = GPROTEIN_CLASSES.index("Gi/o")
    gi_hit = float((Ycur[blind][:, gi] > 0).mean())

    # how far is each blind receptor from what was known then?
    nn = centred_cos(X[blind], X[tr]).max(1)
    strata = homology_stratified(probs, Ycur[blind], nn, Yscur[blind], n_perm=a.perm)

    churn = label_churn(snap, names, Ycur)

    d = pd.DataFrame({
        "entry_name": [names[i] for i in blind],
        "predicted": [GPROTEIN_CLASSES[p] for p in pred],
        "today_primary": ["|".join(c for c, v in zip(GPROTEIN_CLASSES, Ycur[i] > 0) if v) for i in blind],
        "today_secondary": ["|".join(c for c, v in zip(GPROTEIN_CLASSES, Yscur[i] > 0) if v) for i in blind],
        "hit": hit, "nn_sim_to_snapshot": np.round(nn, 4),
        **{f"p_{c}": np.round(probs[:, k], 4) for k, c in enumerate(GPROTEIN_CLASSES)},
    }).sort_values("nn_sim_to_snapshot")

    out = {
        "snapshot": {"file": path.name, "retrieved": snap_date,
                     "sources": sorted(snap["source"].unique()), "n_rows_used": int(len(tr)),
                     "class_counts": dict(zip(GPROTEIN_CLASSES, Ytr.sum(0).astype(int).tolist()))},
        "axis": a.axis, "representation": st["repr"], "esm_model": st["esm_model"],
        "blind_set": {"n": int(len(blind)), "top1_hit": m["top1_hit"],
                      "top1_hit_ci95": wilson(int(hit.sum()), len(blind)),
                      "top1_any_hit": m.get("top1_any_hit"), "macro_f1": m.get("macro_f1"),
                      "majority_of_snapshot": {"class": GPROTEIN_CLASSES[maj], "hit": maj_hit},
                      "always_Gi/o_hit": gi_hit, "per_class": m.get("per_class"),
                      "confusion": m.get("confusion")},
        "homology_strata": strata, "label_churn": churn,
        "caveat": ("'absent from the snapshot' equals 'unknown then' only if the snapshot is a complete "
                   "release of the same source; a trimmed snapshot invalidates the blind set."),
    }

    OUTPUT_DIR.mkdir(exist_ok=True)
    d.to_csv(OUTPUT_DIR / "retrospective.csv", index=False)
    (OUTPUT_DIR / "retrospective.json").write_text(json.dumps(out, indent=2, default=float))

    b = out["blind_set"]
    print(f"\n=== blind set: {b['n']} receptors labelled after {snap_date} ===")
    print(f"top-1 hit            : {b['top1_hit']:.3f}  CI95 {b['top1_hit_ci95']}")
    if b["top1_any_hit"] is not None:
        print(f"top-1 primary|secondary: {b['top1_any_hit']:.3f}")
    print(f"macro-F1             : {b['macro_f1'] if b['macro_f1'] is None else round(b['macro_f1'], 3)}")
    print(f"majority of snapshot : {b['majority_of_snapshot']['hit']:.3f}  "
          f"(always predict {b['majority_of_snapshot']['class']})")
    print(f"always Gi/o rule     : {b['always_Gi/o_hit']:.3f}")
    if b["top1_hit"] <= max(b["majority_of_snapshot"]["hit"], b["always_Gi/o_hit"]):
        print("  -> the model does NOT beat the trivial rule on this blind set; report it as such.")
    print("\n" + format_per_class(m))
    print("\nblind set by distance to the then-known receptors")
    print(format_strata(strata))
    print(f"\nlabel churn: {churn['n_changed']}/{churn['n_in_both']} receptors present in both changed "
          f"their primary coupling ({churn['fraction_changed']:.1%})")
    for c in churn["changes"][:10]:
        print(f"   {c['entry_name']:<18}{c['snapshot']:<14} -> {c['today']}")
    print(f"\n-> {OUTPUT_DIR / 'retrospective.csv'}\n-> {OUTPUT_DIR / 'retrospective.json'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", default="", help=f"path to a snapshot CSV (default: newest data/{SNAPSHOT_GLOB})")
    p.add_argument("--axis", default="lr", choices=["lr", "ml"])
    p.add_argument("--perm", type=int, default=200, help="permutation-null draws per stratum")
    main(p.parse_args())
