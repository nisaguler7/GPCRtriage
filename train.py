"""
train.py  -  trains EVERYTHING the app uses, and evaluates it honestly.

    python -m utils.hardware                       # what machine am I on / which ESM-2 to try
    python -m data.fetch_verified_labels           # (internet) verified labels + sequences
    python -m data.fetch_expression                # (internet) HPA expression matrix
    python train.py                                # build features, train DL + MAML + XGBoost, calibrate
    python train.py --quick                        # 1 CV repeat, fewer MAML steps (smoke test)
    python train.py --allow-legacy                 # old 33 hand-typed labels; results NOT publishable

Outputs (models/checkpoints/, outputs/):
    coupling_head.pt   MLP ensemble          maml_head.pt   MAML (meta-trained here, used in app.py)
    ml_pipeline.pkl    XGBoost+homology      conformal.pkl  calibrated conformal sets
    dl_cv_report.json, ml_cv_report.json, outputs/cv_summary.json, outputs/fusion_weights.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import (OUTPUT_DIR, CV_FOLDS, CV_REPEATS, MAML_META_STEPS, GPROTEIN_CLASSES,
                    ESM_MODEL_NAME, SELECTED_REPR, CONFORMAL_ALPHA)


def main(a):
    t0 = time.time()
    # The feature store falls back to the whole sequence when AGENTGPCR_REPR is unset, so forgetting
    # to set it would silently train a different model from the one that was selected and reported.
    # Set it here from the recorded choice (config.SELECTED_REPR) and say so; an explicit env var or
    # --repr still wins.
    import os
    if a.repr:
        os.environ["AGENTGPCR_REPR"] = a.repr
    elif not os.environ.get("AGENTGPCR_REPR"):
        os.environ["AGENTGPCR_REPR"] = SELECTED_REPR
        print(f"[config] AGENTGPCR_REPR unset -> using config.SELECTED_REPR='{SELECTED_REPR}' "
              "(see the comment there for the two numbers to report)")
    TOTAL = 7
    counter = [0]

    def step(k, title, est):
        counter[0] += 1
        k = counter[0]
        print(f"\n>>> [{k}/{TOTAL}] {title}   (elapsed {(time.time() - t0) / 60:.1f} min; this step ~{est})", flush=True)

    from utils.hardware import detect, recommend
    hw = detect()
    print("[hardware]", hw, "\n[hardware] recommended:", recommend(hw))

    from data.feature_engineering import build_feature_store, load_feature_store
    build_feature_store(allow_legacy=a.allow_legacy, force=a.force, esm_name=ESM_MODEL_NAME)
    st = load_feature_store()
    X, Y, Ys, G = st["no_embs"], st["Y"], st["Ys"], st["groups"]
    print(f"\n[data] provenance={st['provenance']}  ESM={st['esm_model']}  labelled={len(Y)}  "
          f"groups={len(np.unique(G))}  orphans={len(st['orphan_idx'])} "
          f"(pseudogene-flagged: {int(st['o_pseudogene'].sum())})")
    print("[data] primary-class counts:", dict(zip(GPROTEIN_CLASSES, Y.sum(0).astype(int).tolist())))
    # A class is only reachable by a top-1 argmax if some receptor has it as its ONLY primary class.
    # Counting primaries hides this: G12/13 has 11 of them and 0 single ones, so it can never be the
    # single right answer and never appears in macro-F1 either. This is the number to check.
    single_counts = dict(zip(GPROTEIN_CLASSES, ((Y > 0) & (Y.sum(1, keepdims=True) == 1)).sum(0).astype(int).tolist()))
    print("[data] SINGLE-primary counts (what top-1 can actually learn):", single_counts)
    top1_blind = [c for c, n in single_counts.items() if n == 0 and Y[:, GPROTEIN_CLASSES.index(c)].any()]
    if top1_blind:
        print(f"[data] {top1_blind} never occur alone -> not predictable as top-1 and outside macro-F1. "
              "Report them from the per-family heads (multi-label section) only.")
    if st["provenance"] != "verified":
        print("[data] WARNING: legacy/unverified labels - do NOT report these results.")
    if len(Y) < 30:
        raise SystemExit(f"Only {len(Y)} labelled receptors: too few for honest CV/conformal. "
                         "Run data.fetch_verified_labels first.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "representation.json").write_text(json.dumps(
        {"repr": st["repr"], "esm_model": st["esm_model"], "dim": int(X.shape[1])}))
    print(f"[data] feature representation: {st['repr']} (dim {X.shape[1]})")
    summary = {"representation": st["repr"], "provenance": st["provenance"], "esm_model": st["esm_model"], "n_labelled": int(len(Y)),
               "class_counts": dict(zip(GPROTEIN_CLASSES, Y.sum(0).astype(int).tolist())),
               "single_primary_counts": single_counts, "not_top1_predictable": top1_blind, "axes": {},
               # The reporting hierarchy, recorded in the artefact so a reader of this file alone
               # cannot mistake the top-1 numbers for the result. See the README.
               "primary_metric": "per-family AUROC / AP (multi-label), under 'multilabel'",
               "calibrated_statement": "conformal sets, under 'conformal'",
               "secondary_metric": ("top-1 hit and macro-F1, under 'axes' - a convenience. macro-F1 "
                                    "is averaged only over classes that have a single-primary "
                                    "receptor (see macro_f1_classes), and a class listed in "
                                    "not_top1_predictable cannot be a top-1 output at all.")}
    quick = a.quick

    # 1) DL
    step(1, "MLP (DL) grid search + baselines", "10-15 min full / 1 min quick")
    from models.dl_model import train_coupling_head
    _, dl_rep = train_coupling_head(X, Y, G, Ys, quick=quick,
                                    epoch_grid=(30, 120) if quick else (30, 60, 120, 240))
    summary["axes"]["dl"] = dl_rep["chosen"]["cv"]
    oofs = {"dl": dl_rep["_oof"]}
    summary["baselines"] = dl_rep["baselines"]

    step(2, "Logistic regression axis", "<1 min")
    # 1b) Logistic regression axis (was the best model in the first real-data run)
    from models.linear_model import LogRegAxis
    from models.evaluation import baseline_logreg
    from models.evaluation import cross_validate as _cv
    lcv = _cv(baseline_logreg(X, Y), Y, G, Ys, CV_FOLDS, 1 if quick else CV_REPEATS)
    summary["axes"]["lr"] = lcv["metrics"]
    oofs["lr"] = lcv["oof"]
    LogRegAxis().fit(X, Y).save()
    print(f"[LR] grouped-CV top1={lcv['metrics']['top1_hit']:.3f} macro-F1={lcv['metrics'].get('macro_f1', float('nan')):.3f}")

    # 1c) Multi-label family heads (GtoPdb primary + secondary + experimental support from >= 2 labs)
    step(3, "Multi-label family heads (per-family AUROC / AP)", "<1 min")
    from models.multilabel import fit_heads, coupling_positives, format_multilabel
    P = coupling_positives(Y, Ys, st["Yexp"])
    heads, mlab = fit_heads(X, P, Y, G, CV_FOLDS, 1 if quick else CV_REPEATS)
    heads.save()
    summary["multilabel"] = {"n_positives": dict(zip(GPROTEIN_CLASSES, P.sum(0).astype(int).tolist())),
                             "n_experimental_only": int(((st["Yexp"] > 0) & ((Y + Ys) == 0)).sum()),
                             "families": mlab["metrics"],
                             "families_calibrated": mlab.get("metrics_calibrated"),
                             "flag_rule": (f"calibrated score >= the threshold whose out-of-fold FPR is "
                                           f"within config.FAMILY_FLAG_MAX_FPR, and CV AUROC above the "
                                           f"family's permutation null")}
    print("[multilabel] positives per family:", summary["multilabel"]["n_positives"],
          "| experimental-only positives (not curated in GtoPdb):", summary["multilabel"]["n_experimental_only"])
    # the calibrated metrics carry the operating point actually used for flagging
    print(format_multilabel(mlab.get("metrics_calibrated", mlab["metrics"])))
    print("[multilabel] families flagged for orphans:", [GPROTEIN_CLASSES[c] for c in heads.thresholds],
          "| never flagged (no CV signal):", heads.unflagged)

    step(0, "MAML meta-training + CV", "10-15 min full / 1 min quick")
    # 2) MAML  (meta-trained here, evaluated by the same grouped CV, saved for app.py)
    from models.maml import NeighbourMAML, maml_cv_fit_predict
    from models.evaluation import cross_validate
    steps = 80 if quick else MAML_META_STEPS
    mcv = cross_validate(maml_cv_fit_predict(X, Y, G, steps=steps), Y, G, Ys, CV_FOLDS, 1 if quick else CV_REPEATS)
    summary["axes"]["maml"] = mcv["metrics"]
    oofs["maml"] = mcv["oof"]
    print(f"[MAML] grouped-CV top1={mcv['metrics']['top1_hit']:.3f} macro-F1={mcv['metrics'].get('macro_f1', float('nan')):.3f}")
    NeighbourMAML().fit(X, Y, G, steps=steps, verbose=True).save()

    step(4, "XGBoost + homology + conformal", "3-5 min")
    # 3) XGBoost + homology + conformal (raises if conformal cannot be trusted)
    from models.ml_model import run_ml_training
    _, _, _, ml_rep = run_ml_training(X, Y, G, Ys, quick=quick)
    summary["axes"]["ml"] = ml_rep["cv"]
    oofs["ml"] = ml_rep["_oof"]
    summary["conformal"] = ml_rep["conformal"]

    step(5, "Expression-similarity axis", "<1 min")
    # 4) Expression-similarity axis (CV skill of the axis alone)
    if st["S_expr"] is not None:
        from models.expression_similarity import expression_knn_cv
        ecv = expression_knn_cv(st["S_expr"], Y, st["label_idx"], G, CV_FOLDS, 1 if quick else CV_REPEATS)
        summary["axes"]["expr"] = ecv["metrics"]
        oofs["expr"] = ecv["oof"]
        print(f"[Expr] expression-neighbour vote top1={ecv['metrics']['top1_hit']:.3f} "
              f"macro-F1={ecv['metrics'].get('macro_f1', float('nan')):.3f}")

    step(6, "Permutation null + fusion weights", "1-2 min")
    # 5) Fusion weights = CV macro-F1 gain over max(majority baseline, permutation-null 95th percentile).
    #    An axis that is not significantly better than label-shuffled scoring gets weight 0.
    from models.evaluation import permutation_null
    base = summary["baselines"]["majority"].get("macro_f1", 0.0)
    gains = {}
    for k, v in summary["axes"].items():
        null = permutation_null(oofs[k], Y)
        v["null95_macro_f1"] = null["macro_f1_null95"]
        v["significant_vs_null"] = bool(v.get("macro_f1", 0.0) > null["macro_f1_null95"])
        gains[k] = max(0.0, v.get("macro_f1", 0.0) - max(base, null["macro_f1_null95"]))
    # 5b) The pooled scores above mix receptors that have a close out-of-fold relative with those that
    #     do not. An orphan is the second kind, so the far stratum - not the pooled number - is what
    #     these axes deliver in use (models/evaluation.py, HOMOLOGY_STRATA_RULE).
    from models.evaluation import nn_similarity_oof, homology_stratified, format_strata
    nn_sim = nn_similarity_oof(X, Y, G, CV_FOLDS, 1 if quick else CV_REPEATS)
    summary["homology_strata"] = {k: homology_stratified(oofs[k], Y, nn_sim, Ys) for k in summary["axes"]}

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "fusion_weights.json").write_text(json.dumps(gains, indent=2))
    (OUTPUT_DIR / "cv_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    # Out-of-fold probabilities of every axis (used by models/tier_calibration.py) and the
    # nearest-out-of-fold-relative similarity the strata are cut on, so they can be recut without
    # retraining. oof_fam and P are the PRIMARY output's own out-of-fold scores and its positives
    # matrix: they were computed and thrown away until now, which left the primary output the only
    # one that could not be re-analysed from disk while the secondary axes could.
    np.savez(OUTPUT_DIR / "oof_axes.npz", Y=Y, Ys=Ys, groups=G, nn_sim=nn_sim,
             oof_fam=mlab["oof"], P=P,
             **{f"oof_{k}": v for k, v in oofs.items()})

    print("\n########## PRIMARY RESULT: per-family (multi-label) ##########")
    print("This is the headline. It is the only view that can express a receptor coupling to several")
    print("G proteins (29 of the labelled receptors do) and the only one in which G12/13 exists at all.")
    print(format_multilabel(mlab.get("metrics_calibrated", mlab["metrics"])))
    cf = summary.get("conformal", {})
    if cf:
        print(f"conformal sets: empirical coverage {cf.get('coverage_mean', float('nan')):.3f} "
              f"(target {1 - CONFORMAL_ALPHA:.2f}), mean set size "
              f"{cf.get('mean_set_size', float('nan')):.2f} - the calibrated statement.")

    print("\n===== SECONDARY: top-1 / macro-F1 (a convenience; see the caveats below) =====")
    print(f"macro-F1 here is averaged over {len(summary['single_primary_counts']) - len(top1_blind)} "
          f"of the {len(GPROTEIN_CLASSES)} classes; {top1_blind or 'none'} cannot be a top-1 output "
          "and is absent from it.")
    print(f"majority baseline : {base:.3f}")
    for k, v in {**summary["baselines"], **summary["axes"]}.items():
        if k != "majority":
            sig = "" if "significant_vs_null" not in v else ("  [> null95]" if v["significant_vs_null"] else "  [NOT above chance]")
            print(f"{k:<18}: macro-F1={v.get('macro_f1', float('nan')):.3f}  top1={v['top1_hit']:.3f}{sig}")
    print("fusion weights    :", {k: round(g, 3) for k, g in gains.items()})
    zeroed = [k for k, g in gains.items() if g == 0.0]
    if zeroed:
        print(f"  {zeroed} scored at or below their own permutation null and were zeroed BY THE RULE, "
              "not by hand. A measured negative result: report it, do not re-weight it "
              "(models/expression_similarity.py explains why the expression axis is kept anyway).")

    print("\n========== by distance to the nearest labelled relative (the orphan case) ==========")
    print("far_half / below_threshold is the stratum an orphan actually falls in.")
    for k, d in summary["homology_strata"].items():
        print(f"\n--- {k} ---\n" + format_strata(d))

    from models.evaluation import format_per_class
    for k in ("lr", "dl", "ml", "maml"):
        if k in summary["axes"]:
            print(f"\n--- per-class grouped-CV report: {k} ---\n" + format_per_class(summary["axes"][k]))
    if sum(gains.values()) == 0:
        print("WARNING: no axis is significantly better than chance - predictions are not usable.")
    print(f"\n[train.py] done in {(time.time() - t0) / 60:.1f} min. Run `python app.py`.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="rebuild the feature store")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--allow-legacy", action="store_true")
    p.add_argument("--repr", default="", help="override config.SELECTED_REPR / AGENTGPCR_REPR")
    main(p.parse_args())
