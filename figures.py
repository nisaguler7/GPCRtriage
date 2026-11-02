"""
figures.py — manuscript figures, drawn from the artefacts the pipeline writes.

    python figures.py                     # -> outputs/figures/fig1..fig3  (.png at 300 dpi and .pdf)
    python figures.py --only 2            # one figure
    python figures.py --dpi 600

Every value is read from outputs/*.json; nothing is typed into this file, so a figure cannot drift
from the reported numbers. A missing artefact is reported with the command that produces it.

  Figure 1  representation comparison (region ablation) + nested evaluation of the selection rule
  Figure 2  does the reported confidence match the observed accuracy (out-of-fold calibration)
  Figure 3  external validation on the orphans with experimental coupling
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import OUTPUT_DIR, GPROTEIN_CLASSES

FIG_DIR = OUTPUT_DIR / "figures"
BLUE, ORANGE, GREY, LIGHT = "#2a78d6", "#eb6834", "#52514e", "#d8d7d3"
INK, MUTED = "#0b0b0b", "#52514e"
HINT = {"region_ablation.json": "python -m models.region_ablation",
        "nested_selection.json": "python -m models.nested_selection",
        "tier_calibration.json": "python -m models.tier_calibration",
        "external_validation.json": "python evaluate_external.py"}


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


# ── Figure 2 ──────────────────────────────────────────────────────────────────

def figure2(dpi):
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
    save(fig, "fig2_calibration", dpi)


# ── Figure 3 ──────────────────────────────────────────────────────────────────

def figure3(dpi):
    import matplotlib.pyplot as plt
    ev = load("external_validation.json")
    fam = ev.get("families", {})
    fams = [c for c in GPROTEIN_CLASSES if c in fam]
    n = ev["overall"]["n"]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={"width_ratios": [1, 1.12]})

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
                     f"{n - fam['Gi/o']['detected']} negatives: its AUROC is not informative.",
                     xy=(0, -0.30), xycoords="axes fraction", fontsize=6.8, color=MUTED)
    ax2.set_xlim(0.3, 1.04)
    ax2.set_ylim(-1.0, len(ev_f) - 0.3)
    ax2.set_title("b  Per-family ranking", loc="left")
    ax2.grid(axis="x", zorder=0); ax2.set_axisbelow(True)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig3_external", dpi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, choices=[1, 2, 3], help="draw a single figure")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    style()
    for i, fn in ((1, figure1), (2, figure2), (3, figure3)):
        if a.only in (None, i):
            fn(a.dpi)


if __name__ == "__main__":
    main()
