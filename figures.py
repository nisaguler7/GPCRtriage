"""
figures.py — manuscript figures, drawn from the artefacts the pipeline writes.

    python figures.py                     # -> outputs/figures/fig1..fig5 and figS1
    python figures.py --only 2            # one figure
    python figures.py --dpi 600

Every value is read from outputs/*.json; nothing is typed into this file, so a figure cannot drift
from the reported numbers. A missing artefact is reported with the command that produces it.

Numbered as the manuscript numbers them, which is by first mention in the text, not by the order
they were written.

  Figure 1   representation comparison (region ablation) + nested evaluation of the selection rule
  Figure 2   one receptor drawn in the membrane with its candidate transducers (the window's own
             widget, rendered offscreen - the only figure not drawn by matplotlib)
  Figure 3   per-family reliability before and after isotonic calibration, and what a flag is worth
  Figure 4   how far the prediction degrades with distance from the labelled set
  Figure 5   external validation on the orphans with experimental coupling
  Figure 6   what a recommended assay panel recovers, against what it costs
  Figure S1  reported confidence against observed accuracy, and accuracy by agreement of the axes

Figure 2 needs PySide6; the others need only matplotlib. Both imports are local to their functions,
so a missing PySide6 costs nothing until Figure 2 is asked for.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import OUTPUT_DIR, GPROTEIN_CLASSES, FAMILY_FLAG_MAX_FPR

FIG_DIR = OUTPUT_DIR / "figures"
BLUE, ORANGE, GREY, LIGHT = "#2a78d6", "#eb6834", "#52514e", "#d8d7d3"
INK, MUTED = "#0b0b0b", "#52514e"
FAMCOL = {"Gs": "#2a78d6", "Gi/o": "#eb6834", "Gq/11": "#4a9e6f", "G12/13": "#8a5fb0"}
HINT = {"region_ablation.json": "python -m models.region_ablation",
        "nested_selection.json": "python -m models.nested_selection",
        "tier_calibration.json": "python -m models.tier_calibration",
        "external_validation.json": "python evaluate_external.py",
        "family_calibration.json": "python -m models.family_calibration",
        "cv_summary.json": "python -m models.homology_strata_report",
        "distance_strata.json": "python -m models.distance_strata",
        "assay_burden.json": "python -m models.assay_burden"}

# The axes, named as the window names them, so a figure and the application cannot disagree.
AXES = {"dl": "Neural network", "lr": "Logistic regression", "maml": "Meta-learning",
        "ml": "Gradient boosting", "expr": "Tissue co-expression"}


def load(name):
    p = OUTPUT_DIR / name
    if not p.exists():
        raise SystemExit(f"{p} not found. Run `{HINT.get(name, '')}` first.")
    return json.loads(p.read_text())


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.labelsize": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "grid.color": LIGHT, "grid.linewidth": 0.6,
    })



def end_labels(ax, ends, colors, x, bold=(), fontsize=7):
    """Name each line at its right-hand end, pushing apart the ones that finish together.

    Two series can land within a hair of each other - Gi/o and Gq/11 both finish near 1.2
    enrichment, logistic regression and gradient boosting both at 0.630 top-1 - and a legend box
    would then cost more space than it saves. The labels are nudged instead.
    """
    span = (max(ends.values()) - min(ends.values())) or 1.0
    prev_y, prev_dy = None, 0.0
    for name, val in sorted(ends.items(), key=lambda kv: kv[1]):
        dy = 0.0 if prev_y is None or val - prev_y > 0.055 * span else prev_dy + 8.0
        ax.annotate(name, (x, val), xytext=(6, -2 + dy), textcoords="offset points",
                    fontsize=fontsize, color=colors[name], va="center",
                    fontweight="bold" if name in bold else "normal")
        prev_y, prev_dy = val, dy

def save(fig, stem, dpi):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=dpi, bbox_inches="tight")
    print(f"-> {FIG_DIR / (stem + '.png')} and .pdf")


# ── Figure 1 ──────────────────────────────────────────────────────────────────

def figure1(dpi):
    import matplotlib.pyplot as plt
    ab, ns = load("region_ablation.json"), load("nested_selection.json")
    c = ab["candidates"]
    order = sorted(c, key=lambda k: c[k]["macro_f1_mean"])
    y = np.arange(len(order))
    mean = np.array([c[k]["macro_f1_mean"] for k in order])
    lo = np.array([c[k]["macro_f1_boot95"][0] for k in order])
    hi = np.array([c[k]["macro_f1_boot95"][1] for k in order])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1.75, 1]})

    ax.axvline(c["whole"]["macro_f1_mean"], color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.annotate("whole sequence", xy=(c["whole"]["macro_f1_mean"], len(order) - 0.3),
                xytext=(3, 0), textcoords="offset points", color=MUTED, fontsize=7.5, va="top")
    for i, k in enumerate(order):
        sel, ctl = k == ab["selected"], c[k].get("control")
        col = BLUE if sel else (ORANGE if ctl else GREY)
        ax.plot([lo[i], hi[i]], [y[i], y[i]], color=col, lw=1.6, alpha=.45,
                solid_capstyle="round", zorder=2)
        ax.plot(mean[i], y[i], "o", ms=6 if sel else 4.5, color=col,
                mec="white", mew=1.0, zorder=3)
    labels = [k + ("  (selected)" if k == ab["selected"] else "  (control)" if c[k].get("control") else "")
              for k in order]
    ax.set_yticks(y, labels)
    for t, k in zip(ax.get_yticklabels(), order):
        if k == ab["selected"]:
            t.set_color(BLUE); t.set_fontweight("bold")
        elif c[k].get("control"):
            t.set_color(ORANGE)
    ax.set_xlabel("macro-F1  (family-grouped CV, 10 repeats)", fontsize=8)
    ax.set_title("a  Region comparison", loc="left")
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.8, len(order) - 0.2)

    names = [("nested", "nested"), ("whole", "whole"), ("TM5in", "TM5in"), (ab["selected"], "combo*")]
    names = [(k, lab) for k, lab in names if k in ns["results"]]
    x = np.arange(len(names))
    m = np.array([ns["results"][k]["macro_f1_mean"] for k, _ in names])
    s = np.array([ns["results"][k]["macro_f1_sd"] for k, _ in names])
    cols = [BLUE if k == "nested" else GREY for k, _ in names]
    ax2.bar(x, m, 0.6, color=cols, yerr=s, capsize=2.5,
            error_kw={"ecolor": MUTED, "elinewidth": 0.8, "capthick": 0.8}, zorder=2)
    for xi, mi, si in zip(x, m, s):
        ax2.annotate(f"{mi:.3f}", (xi, mi + si), textcoords="offset points", xytext=(0, 3),
                     ha="center", fontsize=7.5, color=INK)
    ax2.set_xticks(x, [lab for _, lab in names], fontsize=7)
    ax2.set_ylabel("macro-F1")
    ax2.set_ylim(0, max(m + s) * 1.22)
    ax2.set_title("b  Nested selection", loc="left")
    ax2.annotate("* regions chosen on the full data", xy=(0, -0.185), xycoords="axes fraction",
                 fontsize=6.8, color=MUTED)
    ax2.grid(axis="y", zorder=0)
    ax2.set_axisbelow(True)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig1_representation", dpi)


# -- Figure 2 ------------------------------------------------------------------

def figure3(dpi):
    """What the calibrated per-family output is worth.

    (a) is the claim the paper makes about calibration, and it is drawn from the NESTED run - the
    isotonic fit lives inside the inner folds, so neither curve carries selection optimism.
    (b) and (c) are the other half of a flag: precision alone cannot say whether a flag is
    informative, because a family that three-quarters of receptors couple to is mostly right by
    default. Enrichment over the base rate is what separates the two cases, and the Gi/o and
    G12/13 curves cross in exactly the way that matters.
    """
    import matplotlib.pyplot as plt
    fc = load("family_calibration.json")
    nest = fc["nested"]["families"]
    fams = [c for c in GPROTEIN_CLASSES if c in nest]

    fig = plt.figure(figsize=(7.4, 5.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.04], hspace=0.62, wspace=0.34)

    first_a = None
    for j, fam in enumerate(fams):
        ax = fig.add_subplot(gs[0, j])
        if j == 0:
            first_a = ax
        raw, cal = nest[fam]["raw"], nest[fam]["calibrated"]
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.7, ls=(0, (4, 3)), zorder=1)
        ax.axhline(cal["base_rate"], color=LIGHT, lw=1.0, zorder=1)
        for d, col, lab, fill in ((raw, GREY, "raw", "white"), (cal, BLUE, "calibrated", None)):
            b = [x for x in d["bins"] if x["n"]]
            xs = [x["mean_predicted"] for x in b]
            ys = [x["observed_rate"] for x in b]
            ax.plot(xs, ys, color=col, lw=1.3, alpha=.85, zorder=2, label=lab)
            ax.scatter(xs, ys, s=[9 + 2.2 * x["n"] ** 0.62 for x in b], color=fill or col,
                       edgecolors=col, linewidths=1.1, zorder=3)
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.04, 1.04)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_title(fam, loc="left", color=FAMCOL[fam])
        ax.annotate(f"ECE {raw['ece']:.3f} -> {cal['ece']:.3f}", xy=(0.04, 0.90),
                    xycoords="axes fraction", fontsize=7, color=INK)
        ax.annotate("base rate", xy=(0.0, cal["base_rate"]), xytext=(1, 2),
                    textcoords="offset points", ha="left", fontsize=6.2, color=MUTED)
        if j == 0:
            ax.set_ylabel("observed rate", fontsize=8)
            ax.legend(frameon=False, loc="lower right", handlelength=1.0, fontsize=6.8,
                      borderaxespad=0.1, labelspacing=0.25)
        ax.set_xlabel("predicted", fontsize=7.5, labelpad=1.5)
        ax.grid(zorder=0)
        ax.set_axisbelow(True)
    # (b) and (c) use ax.set_title(loc="left"), which starts at the AXES edge. (a) spans four
    # subplots so it cannot be an axes title - the first one already carries its family name - but
    # it has to begin at the same x, or the three panel labels do not line up.
    fig.text(first_a.get_position().x0, 0.972,
             "a  Reliability per family, nested: before and after isotonic calibration",
             fontsize=9.5, fontweight="bold", color=INK)

    sweep = fc["fpr_sweep"]
    budgets = sorted(float(k) for k in sweep)

    def at(b, fam, key):
        row = (sweep.get(str(b)) or sweep.get(f"{b:g}") or {}).get(fam) or {}
        return row.get(key, np.nan)

    panels = (("precision", "precision of the flag", "b  How often a flag is right", None),
              ("enrichment", "enrichment over the base rate", "c  How much a flag tells you", 1.0))
    # The bottom two panels are placed by hand rather than by the gridspec. Spanning two of its
    # four columns left only one column gap between them, and (b)'s end labels sit in that gap, so
    # (c)'s own y label and panel letter crowded them. The gutter here is twice as wide.
    lower = ((0.125, 0.11, 0.335, 0.2997), (0.565, 0.11, 0.335, 0.2997))
    for col_i, (key, ylab, title, ref) in enumerate(panels):
        ax = fig.add_axes(lower[col_i])
        if ref is not None:
            ax.axhline(ref, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
            ax.annotate("no information beyond the base rate", xy=(budgets[0], ref),
                        xytext=(2, 3), textcoords="offset points", fontsize=6.8, color=MUTED)
        ax.axvline(FAMILY_FLAG_MAX_FPR, color=ORANGE, lw=0.9, alpha=.6, zorder=1)
        ax.annotate(f"budget in use ({FAMILY_FLAG_MAX_FPR:g})", xy=(FAMILY_FLAG_MAX_FPR, 0.985),
                    xycoords=("data", "axes fraction"), xytext=(3, 0), textcoords="offset points",
                    fontsize=6.8, color=ORANGE, va="top")
        ends = {}
        for fam in fams:
            v = [at(b, fam, key) for b in budgets]
            ends[fam] = v[-1]
            ax.plot(budgets, v, "-o", ms=4.5, lw=1.4, color=FAMCOL[fam], mec="white", mew=0.9,
                    label=fam, zorder=3)
        end_labels(ax, ends, FAMCOL, budgets[-1])
        ax.set_xticks(budgets, [f"{b:g}" for b in budgets])
        ax.set_xlim(budgets[0] - 0.012, budgets[-1] + 0.062)
        ax.set_xlabel("out-of-fold false-positive rate allowed", fontsize=8)
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_title(title, loc="left")
        ax.grid(zorder=0)
        ax.set_axisbelow(True)
    save(fig, "fig3_calibration", dpi)


# -- Figure 3 ------------------------------------------------------------------

def figure4(dpi):
    """What distance from the labelled set costs - for the PER-FAMILY output, not only top-1.

    The previous version showed top-1 accuracy for one axis and macro-F1, and said nothing about
    the four calibrated heads the paper leads with. That panel is kept as (c), because the top-1
    degradation is real and is what the text has always described; (a), (b) and (d) are what the
    claim actually needs.

    The strata are quantiles of similarity to the nearest relative in the fold that held the
    receptor out, and they OVERLAP: the hardest quartile is a subset of the far half, so the counts
    do not sum to 184. Said on the figure, because three points invite being read as a partition.
    """
    import matplotlib.pyplot as plt
    d = load("distance_strata.json")
    h = load("cv_summary.json")["homology_strata"]["dl"]["strata"]
    order = ["near_half", "far_half", "hardest_quartile"]
    nice = {"near_half": "near half", "far_half": "far half", "hardest_quartile": "hardest 25 %"}
    x = np.arange(len(order))

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.9))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # (a) per-family AUROC by stratum, with grouped intervals and the positive count
    for c, fam in enumerate(GPROTEIN_CLASSES):
        xs, ys, los, his = [], [], [], []
        for k, s in enumerate(order):
            e = d["per_family"][s]["families"][fam]
            if not e["estimable"]:
                ax_a.annotate("n.e.", (k + (c - 1.5) * 0.085, 0.42), ha="center", fontsize=6,
                              color=FAMCOL[fam])
                continue
            xs.append(k + (c - 1.5) * 0.085)
            ys.append(e["auroc"])
            los.append(e["auroc_ci95"][0])
            his.append(e["auroc_ci95"][1])
        ax_a.plot(xs, ys, "-o", ms=4.2, lw=1.3, color=FAMCOL[fam], mec="white", mew=0.8, zorder=4,
                  label=fam)
        for xi, lo, hi in zip(xs, los, his):
            ax_a.plot([xi, xi], [lo, hi], color=FAMCOL[fam], lw=1.3, alpha=0.40,
                      solid_capstyle="round", zorder=3)
    ax_a.axhline(0.5, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax_a.annotate("no discrimination", (len(order) - 1.5, 0.5), xytext=(0, 3),
                  textcoords="offset points", fontsize=6.5, color=MUTED)
    ax_a.set_xticks(x, [nice[k].replace(" ", chr(10), 1) + chr(10) +
                        "n = " + str(d["per_family"][k]["n"]) for k in order], fontsize=7)
    ax_a.set_xlim(-0.45, len(order) - 0.55)
    ax_a.set_ylim(0.33, 1.0)
    ax_a.set_ylabel("per-family AUROC, out of fold", fontsize=8)
    ax_a.set_title("a  The four calibrated heads", loc="left")
    ax_a.legend(frameon=False, fontsize=6.8, ncol=2, handlelength=1.1, columnspacing=0.9,
                loc="lower left", borderaxespad=0.2)
    ax_a.grid(axis="y", zorder=0)
    ax_a.set_axisbelow(True)

    # (b) conformal coverage by stratum: does the guarantee travel?
    cov = [d["conformal"][k]["coverage"] for k in order]
    ax_b.axhline(0.90, color=GREY, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax_b.annotate("0.90 target", (len(order) - 0.6, 0.90), xytext=(0, 4),
                  textcoords="offset points", fontsize=6.8, color=MUTED)
    ax_b.plot(x, cov, "-o", ms=6, lw=1.8, color=ORANGE, mec="white", mew=1.0, zorder=4)
    for xi, v in zip(x, cov):
        ax_b.annotate(f"{v:.3f}", (xi, v), xytext=(0, 8), textcoords="offset points",
                      ha="center", fontsize=7.5, color=INK)
    ax_b.set_xticks(x, [nice[k].replace(" ", chr(10), 1) for k in order], fontsize=7)
    ax_b.set_xlim(-0.3, len(order) - 0.55)
    ax_b.set_ylim(0.80, 0.99)
    ax_b.set_ylabel("empirical conformal coverage", fontsize=8)
    ax_b.set_title("b  Does the guarantee travel?", loc="left")
    ax_b.grid(axis="y", zorder=0)
    ax_b.set_axisbelow(True)

    # (c) the previous panel, retained: the top-1 degradation the text has always described
    for key, lab, col in (("top1_hit", "top-1 accuracy", BLUE), ("macro_f1", "macro-F1", GREY)):
        v = [h[k][key] for k in order]
        ax_c.plot(x, v, "-o", ms=5, lw=1.5, color=col, mec="white", mew=0.9, zorder=4, label=lab)
        for xi in (0, len(order) - 1):
            ax_c.annotate(f"{v[xi]:.3f}", (x[xi], v[xi]),
                          xytext=(0, 8 if col is BLUE else -13),
                          textcoords="offset points", ha="center", fontsize=7, color=col)
    ax_c.set_xticks(x, [nice[k].replace(" ", chr(10), 1) for k in order], fontsize=7)
    ax_c.set_xlim(-0.3, len(order) - 0.55)
    ax_c.set_ylim(0.45, 0.90)
    ax_c.set_ylabel("single-label axis, out of fold", fontsize=8)
    ax_c.set_title("c  The single-label output", loc="left")
    ax_c.legend(frameon=False, fontsize=7, handlelength=1.2, loc="lower left", borderaxespad=0.2)
    ax_c.grid(axis="y", zorder=0)
    ax_c.set_axisbelow(True)

    # (d) where the deployed set actually sits on this axis
    dp = d["deployed"]
    lab_s, orp_s = np.array(dp["labelled_sims"]), np.array(dp["orphan_sims"])
    bins = np.linspace(min(lab_s.min(), orp_s.min()), max(lab_s.max(), orp_s.max()), 22)
    ax_d.hist(lab_s, bins=bins, density=True, histtype="stepfilled", color=LIGHT,
              edgecolor=GREY, lw=0.9, zorder=2, label=f"labelled, n = {len(lab_s)}")
    ax_d.hist(orp_s, bins=bins, density=True, histtype="step", color=ORANGE, lw=1.6, zorder=3,
              label=f"orphans, n = {len(orp_s)}")
    ax_d.axvline(dp["median_labelled"], color=GREY, lw=1.0, ls=(0, (4, 3)), zorder=4)
    ax_d.set_ylim(0, ax_d.get_ylim()[1] * 1.38)
    ax_d.set_xlabel("similarity to the nearest labelled relative", fontsize=8)
    ax_d.set_ylabel("density", fontsize=8)
    ax_d.set_title("d  Where the 75 orphans sit", loc="left")
    ax_d.legend(frameon=False, fontsize=7, handlelength=1.2, loc="upper right", borderaxespad=0.3)
    # centred under (d), not left-aligned on its axes: the second line is much the shorter of the
    # two, and left-aligning both put the block visibly off to the left of the panel it belongs to
    ax_d.annotate(f"Dashed: the near / far cut. Of {dp['n']} orphans, "
                  f"{dp['in_far_half']} fall in the far half," + chr(10) +
                  f"{dp['in_hardest_quartile']} in the hardest quartile and "
                  f"{dp['below_labelled_range']} below the labelled range.",
                  xy=(0.5, -0.34), xycoords="axes fraction", fontsize=6.8, color=MUTED,
                  ha="center", va="top")
    ax_d.grid(axis="y", zorder=0)
    ax_d.set_axisbelow(True)

    # one line, this note ran the full width of (a) and on into (b)'s column, where it read as
    # (b)'s footnote. Broken in two it stays under the panel it describes.
    ax_a.annotate("Strata overlap: the hardest quartile is part of the far half." + chr(10) +
                  "n.e. = too few of one class to estimate.",
                  xy=(0, -0.44), xycoords="axes fraction", fontsize=6.6, color=MUTED, va="top")
    fig.tight_layout(h_pad=1.6, w_pad=2.4)
    save(fig, "fig4_homology", dpi)



# ── Figure 4 ──────────────────────────────────────────────────────────────────

def figure5(dpi):
    import matplotlib.pyplot as plt
    ev = load("external_validation.json")
    fam = ev.get("families", {})
    fams = [c for c in GPROTEIN_CLASSES if c in fam]
    n = ev["overall"]["n"]

    # (b) carries two-line y tick labels outside its axes, so equal gridspec columns leave its
    # drawing area visibly smaller than (a)'s and the pair reads as off-centre. The wider column
    # and the larger pad below buy back the room the labels take.
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.5),
                                  gridspec_kw={"width_ratios": [1, 1.34]})

    x = np.arange(len(fams)); w = 0.36
    obs = [fam[c].get("top_k", {}).get("10", {}).get("hits", np.nan) for c in fams]
    chance = [fam[c].get("top_k", {}).get("10", {}).get("expected_by_chance", np.nan) for c in fams]
    ax.bar(x - w / 2 - 0.01, obs, w, color=BLUE, label="detected in assays", zorder=2)
    ax.bar(x + w / 2 + 0.01, chance, w, color=ORANGE, label="chance", zorder=2)
    for xi, o, ch in zip(x, obs, chance):
        ax.annotate(f"{o:.0f}", (xi - w / 2 - 0.01, o), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=7.5, color=INK)
        ax.annotate(f"{ch:.1f}", (xi + w / 2 + 0.01, ch), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, fams)
    ax.set_ylabel("receptors among the 10 highest ranked", fontsize=8)
    ax.set_ylim(0, 13.6)
    ax.set_title("a  Top-10 against chance", loc="left")
    ax.legend(frameon=False, loc="upper center", ncol=2, handlelength=1.1, columnspacing=1.0,
              fontsize=7.5, borderaxespad=0.1)
    ax.grid(axis="y", zorder=0); ax.set_axisbelow(True)

    ev_f = [c for c in fams if fam[c].get("auroc") is not None]
    y = np.arange(len(ev_f))[::-1]
    au = np.array([fam[c]["auroc"] for c in ev_f])
    lo = np.array([fam[c]["auroc_ci95"][0] for c in ev_f])
    hi = np.array([fam[c]["auroc_ci95"][1] for c in ev_f])
    ax2.axvline(0.5, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax2.annotate("no discrimination", xy=(0.5, -0.62), xytext=(0, 0), textcoords="offset points",
                 color=MUTED, fontsize=7.5, ha="center", va="center")
    for i, c in enumerate(ev_f):
        col = GREY if lo[i] <= 0.5 else BLUE          # grey: the interval includes chance
        ax2.plot([lo[i], hi[i]], [y[i], y[i]], color=col, lw=1.8, alpha=.45, solid_capstyle="round", zorder=2)
        ax2.plot(au[i], y[i], "o", ms=6, color=col, mec="white", mew=1.0, zorder=3)
        ax2.annotate(f"{au[i]:.2f}", (au[i], y[i]), xytext=(0, 8), textcoords="offset points",
                     ha="center", fontsize=7.5, color=INK)
    ax2.set_yticks(y, [f"{c}\n{fam[c]['detected']} of {n} detected" for c in ev_f], fontsize=7.5)
    ax2.set_xlabel("AUROC of the family ranking  [95 % bootstrap]")
    if "Gi/o" in ev_f and fam["Gi/o"]["detected"] >= fam["Gi/o"]["n"] - 6:
        ax2.annotate(f"Gi/o was detected for {fam['Gi/o']['detected']} of {n} receptors, leaving "
                     f"{n - fam['Gi/o']['detected']} negatives:" + chr(10) +
                     "its AUROC is not informative.",
                     xy=(0.5, -0.26), xycoords="axes fraction", fontsize=6.8, color=MUTED,
                     ha="center", va="top")
    ax2.set_xlim(0.3, 1.04)
    ax2.set_ylim(-1.0, len(ev_f) - 0.3)
    ax2.set_title("b  Per-family ranking", loc="left")
    ax2.grid(axis="x", zorder=0); ax2.set_axisbelow(True)
    fig.tight_layout(w_pad=4.0)
    save(fig, "fig5_external", dpi)


# -- Figure 5 ------------------------------------------------------------------

def figure2(dpi, receptor="gpr52_human"):
    """One receptor in the membrane with its candidate transducers - the window's own widget.

    Drawn by Qt rather than matplotlib, and deliberately so: this is the figure that shows what a
    reader of the application actually sees, so re-drawing it here in a second style would let the
    paper and the program disagree. The palette is the application's light theme for the same
    reason. Solid fill marks the conformal set, an outline marks a family that is flagged but not
    in the set.
    """
    import os
    os.environ.setdefault("AGENTGPCR_QUIET", "1")
    from PySide6.QtWidgets import QApplication, QWidget, QVBoxLayout
    from PySide6.QtGui import QPainter, QPdfWriter, QPixmap
    from PySide6.QtCore import QMarginsF, QPoint, Qt

    app = QApplication.instance() or QApplication([])
    import gpcrtriage as ui

    r = ui.row_of(receptor)
    if r is None:
        raise SystemExit(f"{receptor} is not in outputs/orphan_predictions.csv")
    scores = (ui.BY_NAME.get(receptor) or {}).get("family_scores") or {}
    cset = ui.conformal_members(r["conformal_set"])
    flags = [c for c in GPROTEIN_CLASSES if c in str(r.get("family_candidates") or "")]
    cands = [(c, True, c in flags) for c in sorted(cset, key=lambda k: -float(scores.get(k, 0)))]
    cands += [(c, False, True) for c in flags if c not in cset]

    app.setStyleSheet(ui.stylesheet(ui.LIGHT))
    host = QWidget()
    host.setObjectName("root")
    lay = QVBoxLayout(host)
    lay.setContentsMargins(0, 0, 0, 0)
    diagram = ui.CouplingDiagram(ui.LIGHT)
    diagram.set_receptor(str(r["gene"]), cands, "")
    lay.addWidget(diagram)
    # 320 is the widget's own minimum height and asking for less changes nothing: the room below
    # the labels is reserved for a receptor carrying four candidate transducers, not wasted.
    host.resize(720, 320)
    # Laid out and polished, but never mapped to the screen. The obvious alternative,
    # QT_QPA_PLATFORM=offscreen, renders every label as an empty box: that plugin brings no font
    # database with it, so the diagram survives and the text does not.
    host.setAttribute(Qt.WA_DontShowOnScreen, True)
    host.show()
    app.processEvents()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    scale = max(1, round(dpi / 96))
    pm = QPixmap(host.size() * scale)
    pm.setDevicePixelRatio(scale)
    host.render(pm)
    pm.save(str(FIG_DIR / "fig2_schematic.png"))

    pdf = QPdfWriter(str(FIG_DIR / "fig2_schematic.pdf"))
    pdf.setResolution(96)                      # one widget pixel -> one PDF point at 96 dpi
    pdf.setPageMargins(QMarginsF(0, 0, 0, 0))
    painter = QPainter(pdf)
    host.render(painter, QPoint(0, 0))      # the QPainter overload needs an explicit offset
    painter.end()
    print(f"-> {FIG_DIR / 'fig2_schematic.png'} and .pdf  ({r['gene']})")

# ── Figure S1 ─────────────────────────────────────────────────────────────────

def figureS1(dpi):
    """The tier machinery: reported confidence against observed accuracy, and accuracy by how many
    axes agree. Supplementary rather than main text because the tiers are built on a top-1 metric
    and the paper's headline is per-family - Figure 2 is the calibration that carries the claim."""
    import matplotlib.pyplot as plt
    tc = load("tier_calibration.json")
    conf = tc["by_confidence"]
    keys = [k for k in ("low", "middle", "high") if conf.get(k, {}).get("n")]
    xs = np.array([conf[k]["mean_confidence"] for k in keys])
    ys = np.array([conf[k]["hit"] for k in keys])
    err = np.array([[ys[i] - conf[k]["hit_ci95"][0] for i, k in enumerate(keys)],
                    [conf[k]["hit_ci95"][1] - ys[i] for i, k in enumerate(keys)]]).clip(0)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    lim = [min(xs.min(), ys.min()) - .12, 1.0]
    ax.plot(lim, lim, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.annotate("perfect calibration", xy=(lim[1] - .145, lim[1] - .105), color=MUTED, fontsize=7.5, rotation=38)
    ax.errorbar(xs, ys, yerr=err, fmt="o", ms=7, color=BLUE, mec="white", mew=1.1,
                ecolor=BLUE, elinewidth=1.4, capsize=3, alpha=.95, zorder=3)
    ax.plot(xs, ys, color=BLUE, lw=1.2, alpha=.5, zorder=2)
    for x, yv, k in zip(xs, ys, keys):
        ax.annotate(f"{k}  (n = {conf[k]['n']})", (x, yv), textcoords="offset points",
                    xytext=(8, -10), fontsize=7.5, color=MUTED)
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel("mean reported confidence")
    ax.set_ylabel("observed accuracy (out of fold)")
    ax.set_title("a  Confidence against accuracy", loc="left")
    ax.grid(zorder=0); ax.set_axisbelow(True)
    ax.annotate(f"expected calibration error {tc['ece_tertiles']:.3f}",
                xy=(0.98, 0.04), xycoords="axes fraction", ha="right", fontsize=7.5, color=MUTED)

    ag = {k: v for k, v in tc["by_agreement"].items() if v["n"]}
    x = np.arange(len(ag))
    vals = np.array([v["hit"] for v in ag.values()])
    e2 = np.array([[v["hit"] - v["hit_ci95"][0] for v in ag.values()],
                   [v["hit_ci95"][1] - v["hit"] for v in ag.values()]]).clip(0)
    ax2.bar(x, vals, 0.58, color=BLUE, yerr=e2, capsize=3,
            error_kw={"ecolor": MUTED, "elinewidth": 0.8, "capthick": 0.8}, zorder=2)
    for xi, v, up, d in zip(x, vals, e2[1], ag.values()):
        ax2.annotate(f"{v:.2f}\nn = {d['n']}", (xi, v + up), textcoords="offset points", xytext=(0, 4),
                     ha="center", fontsize=7.5, color=INK)
    ax2.set_xticks(x, [k.replace(" agree", "\nagree") for k in ag], fontsize=7.5)
    ax2.set_ylabel("observed accuracy (out of fold)")
    ax2.set_ylim(0, 1.18)
    ax2.set_title("b  Accuracy by agreement of the axes", loc="left")
    ax2.grid(axis="y", zorder=0); ax2.set_axisbelow(True)
    fig.tight_layout(w_pad=2.2)
    save(fig, "figS1_tiers", dpi)


# The functions below appear in the order they were written, not in figure order;
# main() dispatches by number.
# ── Figure 6 ──────────────────────────────────────────────────────────────────

def figure6(dpi):
    """What the recommended panel recovers, against what it costs.

    Both panels share one x axis - mean families assayed per receptor - because that is the only
    plane on which the three outputs can be compared to each other and to a rule that uses no model
    at all. The comparator that matters is the constant panel in order of base rate: it is what an
    experimentalist would do unaided, and a curve is only a contribution where it sits above it.

    The staircase is drawn as a line between its integer points, not as a step, because the
    intermediate burdens are reachable without a model by assaying two families for some receptors
    and one for the rest. Comparing against the step alone would flatter every curve.
    """
    import matplotlib.pyplot as plt
    r = load("assay_burden.json")
    c, oc = r["cohort"], r.get("orphan_cost")
    GREEN, PURPLE = FAMCOL["Gq/11"], FAMCOL["G12/13"]

    def xy(pts, key):
        p = sorted(pts, key=lambda q: q["burden"])
        return [q["burden"] for q in p], [q[key] for q in p]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
    for ax, key, title, ylab in (
            (axes[0], "receptor", "a  At least one documented coupling",
             "fraction of receptors"),
            (axes[1], "coupling", "b  All documented couplings",
             f"fraction of the {c['n_documented_couplings']} couplings")):
        # darker than LIGHT: a #d8d7d3 dashed line survives the screen but not a printed column
        ax.plot(*xy(r["random"], key), color="#b4b3af", lw=1.3, ls=(0, (4, 3)), zorder=1,
                label="random panel, matched size")
        ax.plot(*xy(r["prevalence"], key), color=GREY, lw=1.4, marker="s", ms=4.2, mec="white",
                mew=0.8, zorder=3, label="constant panel, prevalence order")
        ax.plot(*xy(r["flags"], key), color=BLUE, lw=1.7, zorder=4, label="per-family flags")
        ax.plot(*xy(r["conformal"], key), color=ORANGE, lw=1.7, zorder=4, label="conformal set")
        ax.plot(*xy([p for p in r["topk"] if p["k"]], key), color=GREEN, lw=0, marker="^", ms=5,
                mec="white", mew=0.8, zorder=5, label="top-k by fused score")
        n = r["nearest"]
        ax.plot(n["burden"], n[key], marker="D", ms=5, color=PURPLE, mec="white", mew=0.8,
                zorder=5, label="nearest labelled relative")
        # the two operating points in use, ringed rather than relabelled
        for p, col in ((r["operating_point"], BLUE), (r["conformal_operating_point"], ORANGE)):
            ax.plot(p["burden"], p[key], "o", ms=9, mfc="none", mec=col, mew=1.6, zorder=6)
        ax.set_xlim(0, 4.05)
        ax.set_ylim(0, 1.04)
        ax.set_xlabel("mean families assayed per receptor")
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_title(title, loc="left")
        ax.grid(zorder=0)
        ax.set_axisbelow(True)

    v = r["vs_prevalence"]
    op, cp = v["operating_point"], v["conformal_operating_point"]
    axes[0].annotate(f"flags, FPR budget {r['operating_point']['budget']:.2f}\n"
                     f"{op['receptor_delta']:+.3f} against the constant panel",
                     xy=(op["burden"], op["receptor"]), xytext=(14, -26), textcoords="offset points",
                     fontsize=6.8, color=BLUE, ha="left",
                     arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7, shrinkA=0, shrinkB=6))
    axes[0].annotate(f"conformal, α = {r['conformal_operating_point']['alpha']:.2f}\n"
                     f"{cp['receptor_delta']:+.3f} against the constant panel",
                     xy=(cp["burden"], cp["receptor"]), xytext=(16, -14), textcoords="offset points",
                     fontsize=6.8, color=ORANGE, ha="left", va="top",
                     arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.7, shrinkA=0, shrinkB=6))
    if oc:
        # centred under (b), as in Figure 5: left-aligned on the axes, the long first line ran out
        # past the right edge and the short second one left the block looking shunted sideways
        axes[1].annotate(f"On the {oc['n_orphans']} orphans the flag panel costs "
                         f"{oc['assays']} assays\nagainst {oc['complete_panel']} for a complete "
                         f"four-family panel,\n{oc['reduction_pct']:.0f} % fewer. "
                         f"{oc['unflagged']} receptors get no panel.",
                         xy=(0.5, -0.26), xycoords="axes fraction", fontsize=6.8, color=MUTED,
                         ha="center", va="top")
    axes[1].legend(frameon=False, loc="lower right", handlelength=1.4, fontsize=6.8,
                   borderaxespad=0.1, labelspacing=0.3,
                   bbox_to_anchor=(1.0, -0.01))
    fig.tight_layout(w_pad=4.0)
    save(fig, "fig6_assay_burden", dpi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="draw a single figure: 1-6, or S1")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    style()
    want = (a.only or "").strip().upper()
    for key, fn in (("1", figure1), ("2", figure2), ("3", figure3), ("4", figure4),
                    ("5", figure5), ("6", figure6), ("S1", figureS1)):
        if want in ("", key):
            fn(a.dpi)
    if want and want not in ("1", "2", "3", "4", "5", "6", "S1"):
        raise SystemExit(f"--only {a.only!r}: choose one of 1 2 3 4 5 6 S1")


if __name__ == "__main__":
    main()
