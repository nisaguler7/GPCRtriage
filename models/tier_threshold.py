"""
models/tier_threshold.py
Learn the tier-1 homology cut from cross-validation instead of asserting one.

    python -m models.tier_threshold                 # scan, decide, write outputs/tier_threshold.json
    python -m models.tier_threshold --axis dl       # use a different reference axis

Why the old condition could never fire
  utils/fusion.py required the orphan's nearest labelled neighbour to sit in the top quartile of the
  LABELLED set's leave-one-out nearest-neighbour similarities. Labelled receptors cluster in families,
  so that reference distribution is built from family mates and is high; an orphan has no family mate
  in the labelled set, so its percentile is near zero by construction (median 0.08 over 75 orphans,
  1/75 above 0.75). The condition asked an orphan to look like a member of a labelled family.

The quantity used here (the SAME formula at fitting and at inference)
  nn_sim(r) = max centred cosine from r to every labelled receptor that is NOT in r's own CV group
  (family), with the centring/scaling statistics taken from the labelled set.
  * For an orphan, its family is absent from the labelled set anyway, so "exclude own family" is what
    inference already does implicitly -> the orphan value needs no change.
  * For a labelled receptor, excluding its own group is what makes the two comparable. Without it the
    value is dominated by a family mate and the old mismatch returns.
  The script checks the two distributions overlap before learning anything, and refuses if they do not.

Pre-declared selection rule (fixed before looking at any cut)
  Candidate cuts: deciles 10..90 of the labelled nn_sim.
  A cut is ADMISSIBLE if (a) at least MIN_ABOVE labelled receptors lie above it, and (b) the
  family-level bootstrap 95 % CI of (top-1 hit above the cut - top-1 hit below it) excludes 0.
  Selected: the SMALLEST admissible cut (the most permissive one that still separates), so the tier
  is not made rare just to look precise.
  If no cut is admissible the script says so and recommends dropping the homology condition instead
  of inventing a number - a shallow accuracy gradient is a real result, not a tuning failure.

Reference axis: the axis with the highest grouped-CV macro-F1 is declared in advance to be the
reference ('lr' at the time of writing; --axis overrides it and the choice is recorded).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_DIR, RANDOM_SEED

OOF_PATH = OUTPUT_DIR / "oof_axes.npz"
OUT_PATH = OUTPUT_DIR / "tier_threshold.json"
MIN_ABOVE = 20
N_BOOT = 2000
DECILES = [round(0.1 * k, 1) for k in range(1, 10)]
RULE = (f"candidate cuts = deciles {DECILES} of the labelled nn_sim; admissible if >= {MIN_ABOVE} "
        f"receptors lie above it AND the family-level bootstrap 95% CI of (hit_above - hit_below) "
        f"excludes 0; selected = the smallest admissible cut")


def comparable_nn_sim(X_lab: np.ndarray, groups: np.ndarray, X_query: np.ndarray | None = None,
                      query_groups: np.ndarray | None = None) -> np.ndarray:
    """max centred cosine to labelled receptors outside the query's own group.
    X_query=None -> the labelled set against itself (own group excluded, so also self-excluded)."""
    mu, sd = X_lab.mean(0, keepdims=True), X_lab.std(0, keepdims=True) + 1e-6

    def z(a):
        v = (a - mu) / sd
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    ref = z(X_lab)
    q = ref if X_query is None else z(X_query)
    s = q @ ref.T
    if X_query is None:
        s[groups[:, None] == groups[None, :]] = -1.0
    elif query_groups is not None:
        s[query_groups[:, None] == groups[None, :]] = -1.0
    return s.max(1)


def _boot_groups(groups: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ug}
    return [np.concatenate([members[g] for g in rng.choice(ug, size=len(ug), replace=True)])
            for _ in range(n_boot)]


def _diffs_at(cut: float, nn: np.ndarray, hit: np.ndarray, boots: list[np.ndarray]) -> np.ndarray:
    above = nn >= cut
    out = []
    for ix in boots:
        a = above[ix]
        if a.any() and (~a).any():
            out.append(hit[ix][a].mean() - hit[ix][~a].mean())
    return np.asarray(out)


def scan(nn: np.ndarray, hit: np.ndarray, groups: np.ndarray) -> list[dict]:
    boots = _boot_groups(groups, N_BOOT, RANDOM_SEED)
    rows = []
    for d in DECILES:
        cut = float(np.quantile(nn, d))
        above = nn >= cut
        n_above, n_below = int(above.sum()), int((~above).sum())
        r = {"decile": d, "cut": cut, "n_above": n_above, "n_below": n_below,
             "hit_above": float(hit[above].mean()) if n_above else float("nan"),
             "hit_below": float(hit[~above].mean()) if n_below else float("nan")}
        if n_above >= MIN_ABOVE and n_below >= MIN_ABOVE:
            diffs = []
            for ix in boots:
                a = above[ix]
                if a.any() and (~a).any():
                    diffs.append(hit[ix][a].mean() - hit[ix][~a].mean())
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            r.update(diff=float(np.mean(diffs)), ci95=[float(lo), float(hi)],
                     admissible=bool(lo > 0 or hi < 0) and float(np.mean(diffs)) > 0)
        else:
            r.update(diff=None, ci95=None, admissible=False,
                     note=f"needs >= {MIN_ABOVE} receptors on both sides")
        rows.append(r)
    return rows


def main(a):
    from data.feature_engineering import load_feature_store

    if not OOF_PATH.exists():
        raise SystemExit(f"{OOF_PATH} not found. Run train.py first.")
    z = np.load(OOF_PATH)
    Y, groups = z["Y"], z["groups"]
    axes = sorted(k[4:] for k in z.files if k.startswith("oof_"))
    axis = a.axis or "lr"
    if f"oof_{axis}" not in z:
        raise SystemExit(f"axis '{axis}' not in {OOF_PATH.name} (have: {', '.join(axes)})")

    st = load_feature_store()
    X_lab, X_orph = st["no_embs"], st["o_embs"]
    if len(X_lab) != len(Y):
        raise SystemExit(f"feature store has {len(X_lab)} labelled receptors but {OOF_PATH.name} has "
                         f"{len(Y)}. Re-run train.py so the two agree.")

    nn_lab = comparable_nn_sim(X_lab, groups)
    nn_orph = comparable_nn_sim(X_lab, groups, X_orph)      # orphans have no group in the labelled set

    def q(v):
        return {k: round(float(np.quantile(v, p)), 4)
                for k, p in (("min", 0), ("q1", .25), ("median", .5), ("q3", .75), ("max", 1))}

    dist = {"labelled_family_excluded": {**q(nn_lab), "n": int(len(nn_lab))},
            "orphans": {**q(nn_orph), "n": int(len(nn_orph))}}
    print("[tier] comparable nn_sim (own family excluded, labelled-set centring)")
    for k, v in dist.items():
        print(f"  {k:<26} n={v['n']:<4} min {v['min']:.3f}  q1 {v['q1']:.3f}  median {v['median']:.3f}"
              f"  q3 {v['q3']:.3f}  max {v['max']:.3f}")

    # the cut is only transferable if the orphans live inside the labelled range
    overlap = float(((nn_orph >= nn_lab.min()) & (nn_orph <= nn_lab.max())).mean())
    shift = float(np.median(nn_orph) - np.median(nn_lab))
    print(f"  orphans inside the labelled range: {overlap:.1%} | median shift {shift:+.3f}")
    if overlap < 0.80:
        raise SystemExit(f"only {overlap:.0%} of orphans fall inside the labelled nn_sim range; a cut "
                         "learned on labelled receptors would not transfer. Do not use this route.")

    hit = (Y[np.arange(len(Y)), z[f"oof_{axis}"].argmax(1)] > 0).astype(float)
    print(f"\n[tier] reference axis '{axis}': pooled out-of-fold top-1 hit {hit.mean():.3f}")
    rows = scan(nn_lab, hit, groups)
    print(f"{'decile':>7}{'cut':>8}{'n_above':>9}{'hit_above':>11}{'hit_below':>11}"
          f"{'difference [95% family bootstrap]':>36}")
    for r in rows:
        d = ("".rjust(36) if r["diff"] is None
             else f"{r['diff']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]".rjust(36))
        star = "  *" if r["admissible"] else ""
        print(f"{r['decile']:>7.1f}{r['cut']:>8.3f}{r['n_above']:>9}{r['hit_above']:>11.3f}"
              f"{r['hit_below']:>11.3f}{d}{star}")

    adm = [r for r in rows if r["admissible"]]
    out = {"rule": RULE, "reference_axis": axis, "available_axes": axes,
           "representation": st["repr"], "esm_model": st["esm_model"],
           "distributions": dist, "orphan_overlap": overlap, "median_shift": shift,
           "pooled_hit": float(hit.mean()), "scan": rows, "min_above": MIN_ABOVE, "n_boot": N_BOOT}
    if adm:
        sel = min(adm, key=lambda r: r["cut"])
        n_orph_pass = int((nn_orph >= sel["cut"]).sum())
        # Multiplicity: the rule tested 9 candidate cuts at 95 %, so roughly one false positive is
        # expected by chance. The pre-declared rule is NOT changed here; this is a robustness report.
        # A Bonferroni-adjusted interval (alpha/9) that still excludes 0 means the cut does not rest
        # on having looked nine times.
        boots = _boot_groups(groups, N_BOOT, RANDOM_SEED)
        dif = _diffs_at(sel["cut"], nn_lab, hit, boots)
        alpha_adj = 0.05 / len(DECILES)
        lo_a, hi_a = np.percentile(dif, [100 * alpha_adj / 2, 100 * (1 - alpha_adj / 2)])
        survives = bool(lo_a > 0 or hi_a < 0)
        monotone = all(rows[i]["diff"] is None or rows[i + 1]["diff"] is None
                       or rows[i + 1]["diff"] >= rows[i]["diff"] for i in range(len(rows) - 1))
        out.update(selected_cut=sel["cut"], selected_decile=sel["decile"],
                   n_orphans_above_cut=n_orph_pass,
                   fraction_orphans_above_cut=round(n_orph_pass / len(nn_orph), 4),
                   n_admissible_cuts=len(adm), n_candidates_tested=len(DECILES),
                   bonferroni={"alpha": alpha_adj, "ci": [float(lo_a), float(hi_a)],
                               "excludes_zero": survives},
                   difference_monotone_in_cut=monotone)
        print(f"\nmultiplicity check: {len(adm)}/{len(DECILES)} candidate cuts admissible; "
              f"Bonferroni CI (alpha={alpha_adj:.4f}) [{lo_a:+.3f}, {hi_a:+.3f}] "
              f"-> {'still excludes 0' if survives else 'INCLUDES 0'}")
        print(f"difference monotone in the cut: {monotone} "
              f"(a real homology effect should grow with the cut)")
        if not survives:
            print("  -> treat the cut as provisional: it survives the pre-declared rule but not a "
                  "correction for having tested nine cuts. Report both, and say tier 1 is rare.")
        print(f"\nselected cut: {sel['cut']:.3f} (decile {sel['decile']:.1f}) - smallest admissible")
        print(f"  labelled above it: {sel['n_above']}/{len(nn_lab)}  hit {sel['hit_above']:.3f} "
              f"vs {sel['hit_below']:.3f} below  (diff {sel['diff']:+.3f} {sel['ci95']})")
        print(f"  orphans that would satisfy the homology condition: {n_orph_pass}/{len(nn_orph)} "
              f"({n_orph_pass / len(nn_orph):.1%})")
        if n_orph_pass == 0:
            print("  WARNING: no orphan clears it, so tier 1 would still be unreachable. Prefer "
                  "dropping the homology condition.")
    else:
        out.update(selected_cut=None, recommendation="drop the homology condition from tier 1")
        print("\nNO admissible cut: out-of-fold accuracy does not separate at any decile with a "
              "bootstrap CI excluding 0.")
        print("  This is a result, not a failure: homology support does not predict correctness "
              "strongly enough to gate a confidence tier on it. Recommendation: drop the condition.")

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nrule: {RULE}")
    print(f"-> {OUT_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--axis", default="", help="reference axis (default: lr)")
    main(p.parse_args())
