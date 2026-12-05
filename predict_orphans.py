"""
predict_orphans.py - GUI-independent batch prediction for all orphan GPCRs.

    python predict_orphans.py

Writes outputs/orphan_predictions.csv (one row per orphan) and outputs/orphan_predictions.json.
Requires a finished `python train.py`. Uses the same axes and fusion as the application.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import OUTPUT_DIR


def main():
    from data.feature_engineering import load_feature_store
    from models.dl_model import load_trained_head, predict_with_uncertainty
    from models.linear_model import LogRegAxis
    from models.maml import NeighbourMAML
    from models.ml_model import load_models, predict_orphan
    from utils.fusion import batch_fuse

    import os
    rj = OUTPUT_DIR / "representation.json"
    # Restore the trained representation when AGENTGPCR_REPR is unset, the way gpcrtriage.py,
    # data/report_bundle.py and diag_nn.py already do. This script used to only CHECK and refuse,
    # which was safe but made it the one place that still needed the variable set by hand - and
    # train.py now falls back to config.SELECTED_REPR, so the two disagreed. An explicitly set
    # variable still wins, and a genuine mismatch is still refused below.
    trained = json.loads(rj.read_text()) if rj.exists() else None
    if trained and not os.environ.get("AGENTGPCR_REPR"):
        os.environ["AGENTGPCR_REPR"] = trained["repr"]
        print(f"[predict] AGENTGPCR_REPR unset -> using the trained representation "
              f"'{trained['repr']}' from {rj.name}")
    st = load_feature_store()
    if trained:
        if trained["repr"] != st["repr"] or trained["dim"] != st["o_embs"].shape[1]:
            raise SystemExit(f"Models were trained with representation '{trained['repr']}' (dim {trained['dim']}) but "
                             f"this run uses '{st['repr']}' (dim {st['o_embs'].shape[1]}). Set "
                             f"$env:AGENTGPCR_REPR='{trained['repr']}' (or retrain with the new setting).")
    emb = st["o_embs"]
    _, dl_p, dl_unc = predict_with_uncertainty(load_trained_head(), emb)
    pipe, conf, _ = load_models()
    _, ml_p, sets = predict_orphan(emb, pipe, conf)
    axes = {"dl": dl_p, "lr": LogRegAxis.load().predict_proba(emb),
            "maml": NeighbourMAML.load().predict(emb), "ml": ml_p}
    if st["S_expr"] is not None:
        from models.expression_similarity import expression_vote
        axes["expr"] = expression_vote(st["S_expr"], st["Y"], st["label_idx"], st["orphan_idx"], st["groups_full"])
    out = batch_fuse(st, axes, dl_unc, sets)

    # multi-label family heads: one probability per family + candidate flag (Youden threshold; only families with CV signal)
    from models.multilabel import FamilyHeads
    from config import GPROTEIN_CLASSES
    fh = FamilyHeads.load()
    fam_p = fh.predict_proba(emb)

    rows, js = [], []
    for i, o in enumerate(out):
        r = {"entry_name": o["entry_name"], "gene": o["gene"], "uniprot_id": o["uniprot_id"],
             "status": o["status"], "tier": o["tier"], "predicted_class": o.get("predicted_class", ""),
             "confidence": o["confidence"], "conformal_set": o["conformal_set"],
             "models_agree": o["models_agree"]}
        for a, v in o.get("axis_votes", {}).items():
            r[f"vote_{a}"] = v
        for c, p in o.get("fused_probs", {}).items():
            r[f"p_{c}"] = p
        cand = []
        for c, name in enumerate(GPROTEIN_CLASSES):
            r[f"fam_p_{name}"] = round(float(fam_p[i, c]), 4)
            if o["status"] == "predicted" and c in fh.thresholds and fam_p[i, c] >= fh.thresholds[c]:
                cand.append(name)
        r["family_candidates"] = "|".join(cand) if o["status"] == "predicted" else ""
        ml = o["ml_output"]
        r["nearest_labelled"] = ml.get("nearest_neighbor", "")
        r["nearest_sim"] = round(ml.get("neighbor_sim", 0.0), 3)
        r["reason"] = o.get("reason", "")
        rows.append(r)
        # The per-family scores and flags are the PRIMARY output, but they were written only to the
        # CSV, so orphan_predictions.json - which the application and the report orchestrator read -
        # carried the top-1 record alone and the language model never saw them.
        js.append({**{k: v for k, v in o.items() if k != "orphan_embedding"},
                   "family_scores": {name: round(float(fam_p[i, k]), 4)
                                     for k, name in enumerate(GPROTEIN_CLASSES)},
                   "family_candidates": r["family_candidates"],
                   "family_thresholds": {GPROTEIN_CLASSES[c]: round(float(t), 4)
                                         for c, t in fh.thresholds.items()},
                   "families_never_flagged": list(getattr(fh, "unflagged", []) or [])})
    df = pd.DataFrame(rows)
    # rank-based reporting: per family, rank of every predicted orphan among the predicted orphans (1 = highest score)
    from models.ranking import rank_columns, shortlist
    ok_idx = np.flatnonzero((df["status"] == "predicted").to_numpy())
    for name in GPROTEIN_CLASSES:
        df[f"rank_{name}"] = pd.array([pd.NA] * len(df), dtype="Int64")
        df[f"pct_{name}"] = np.nan
        rk, pc = rank_columns(df[f"fam_p_{name}"].to_numpy(float)[ok_idx])
        df.loc[df.index[ok_idx], f"rank_{name}"] = rk
        df.loc[df.index[ok_idx], f"pct_{name}"] = np.round(pc, 1)
    short = shortlist(df[df["status"] == "predicted"], GPROTEIN_CLASSES, k=10)
    OUTPUT_DIR.mkdir(exist_ok=True)
    short.to_csv(OUTPUT_DIR / "orphan_family_shortlist.csv", index=False)
    df.to_csv(OUTPUT_DIR / "orphan_predictions.csv", index=False)
    (OUTPUT_DIR / "orphan_predictions.json").write_text(json.dumps(js, indent=2, default=float))
    ok = df[df.status == "predicted"]
    print(f"\n{len(ok)} predicted, {len(df) - len(ok)} not predictable")
    print("\n--- PRIMARY: per-family flags (the result) ---")
    print("A receptor can be flagged for several families, which is what the biology does and what a "
          "single class cannot say.")
    print("flagged per family (calibrated score >= the FPR-controlled CV threshold; "
          "families with no CV signal are never flagged):",
          {n: int(ok["family_candidates"].fillna("").str.contains(n, regex=False).sum())
           for n in GPROTEIN_CLASSES})
    print("mean conformal set size:", round(float(
        ok["conformal_set"].apply(lambda s: sum(c in str(s) for c in GPROTEIN_CLASSES)).mean()), 2),
        "- the conformal set is the calibrated statement")
    print("\n--- SECONDARY: top-1 (a convenience) ---")
    print("One class, forced; G12/13 can never appear here. Do not quote it without the per-family "
          "numbers beside it.")
    print("tier counts      :", ok["tier"].value_counts().sort_index().to_dict())
    print("top-1 classes    :", ok["predicted_class"].value_counts().to_dict())
    unflagged = getattr(fh, "unflagged", None)
    if unflagged is None:
        print("NOTE: family heads were saved by an older version (F1-optimal thresholds); run "
              "`python -m models.multilabel --refit` and then this script again.")
    elif unflagged:
        print("families never flagged (CV AUROC not above the permutation null):", unflagged)
    print("\ntop 5 orphans per family by family score (rank among %d predicted orphans; * = also flagged by the threshold)" % len(ok))
    for name in GPROTEIN_CLASSES:
        t = short[short.family == name].head(5)
        print(f"  {name:<7}" + ", ".join(f"{r.gene}{'*' if r.flagged_by_threshold else ''} ({r.score:.2f})" for r in t.itertuples()))
    print(f"-> {OUTPUT_DIR / 'orphan_predictions.csv'}, {OUTPUT_DIR / 'orphan_family_shortlist.csv'} (top 10 per family)")


if __name__ == "__main__":
    main()
