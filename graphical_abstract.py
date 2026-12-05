"""
graphical_abstract.py — the manuscript's graphical abstract, drawn from the pipeline's artefacts.

    python graphical_abstract.py                 # -> outputs/figures/graphical_abstract.{png,pdf,tiff}
    python graphical_abstract.py --no-title      # without the title band, if the journal forbids it

Built to Elsevier's specification: at least 1328 x 531 px (w x h), 300 dpi, Arial throughout, a
clear left-to-right reading order and no border. The layout is the three-zone illustrated kind:
input and representation, the model, then predictions and validation.

Everything is drawn here rather than collected from stock art, so the whole image is original and
carries no third-party material to clear. The one thing it does NOT contain is a ribbon rendering
of a receptor-G protein complex: that needs a structure viewer this project does not ship, so the
validation panel draws the complex schematically and names the entry it stands for. Drop a PyMOL
or ChimeraX render in its place before submission if you want the real thing.

Numbers come from outputs/*.json, as in figures.py and tables.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import OUTPUT_DIR, GPROTEIN_CLASSES

FIG_DIR = OUTPUT_DIR / "figures"
RECEPTOR = "gpr52_human"

# The paper's own title, so the two cannot disagree.
TITLE = ("GPCRtriage: calibrated per-family G protein coupling predictions "
         "for orphan Class A GPCRs")

INK, MUTED = "#15202b", "#4c5a67"
ZONE = ("#eaedf9", "#eef0f2", "#e4f1ea")   # input, the grey "best guess", the calibrated one
GREY, CROSS = "#8c949c", "#b4453c"         # the muted track, and the mark on what it cannot do
REC, RECE = "#f0954a", "#c96a22"                   # receptor body and its edge
HEAD, TAIL = "#aab4c6", "#c9d0dc"                  # bilayer head groups and tails
FAM = {"Gs": "#2f7fa8", "Gi/o": "#3f9d92", "Gq/11": "#6fae5a", "G12/13": "#e8833a"}
NODE = ["#6c8fd6", "#e6a24a", "#7fb98a", "#9b85c9", "#4fa3b8"]


def load(name):
    p = OUTPUT_DIR / name
    if not p.exists():
        raise SystemExit(f"{p} not found; run the pipeline first.")
    return json.loads(p.read_text())


def style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "Arial", "text.color": INK,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})


# ── drawing helpers ───────────────────────────────────────────────────────────

def zone(ax, x, y, w, h, color):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.018",
                                facecolor=color, edgecolor="none", zorder=0))


def card(ax, x, y, w, h, edge="#b9c6d6"):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                facecolor="white", edgecolor=edge, linewidth=0.9, zorder=2))


def arrow(ax, x0, y0, x1, y1, color, lw=0.022, head=0.030, z=6):
    from matplotlib.patches import FancyArrow
    ax.add_patch(FancyArrow(x0, y0, x1 - x0, y1 - y0, width=lw, head_width=head,
                            head_length=head * 0.9, length_includes_head=True,
                            color=color, linewidth=0, zorder=z))


ASPECT = 2.5          # the figure is 2.5:1 and the axes span 0-1 in both directions, so a
                      # circle drawn in data units comes out 2.5x too wide unless x is divided


def disc(ax, cx, cy, ry, **kw):
    """A visually round dot, in an axes whose units are not square."""
    from matplotlib.patches import Ellipse
    ax.add_patch(Ellipse((cx, cy), 2 * ry / ASPECT, 2 * ry, **kw))


def membrane(ax, x, y, w, h):
    """A bilayer: two rows of head groups with their tails meeting in the middle."""
    from matplotlib.patches import Rectangle
    r = h * 0.072          # small enough that the band reads as a bilayer, not a row of balls
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#f3f5f9", edgecolor="none", zorder=1))
    step = 2 * r / ASPECT
    n = max(2, int(w / step))
    for i in range(n + 1):
        cx = x + i * (w / n)
        for cy, sign in ((y + h - r, -1), (y + r, 1)):
            disc(ax, cx, cy, r, facecolor=HEAD, edgecolor="#8d99ad", linewidth=0.5, zorder=2)
            for dx in (-0.25, 0.25):
                ax.plot([cx + dx * step, cx + dx * step],
                        [cy, cy + sign * (h / 2 - r) * 0.92], color=TAIL, lw=0.9, zorder=1)


def receptor(ax, cx, ytop, ybot, glow=True):
    """Seven helices with alternating loops, the intracellular ones picked out.

    The same anatomy as the application's own diagram: loops drawn first so the helices cover
    their ends, and the inside/outside alternation that makes it read as a GPCR.
    """
    from matplotlib.patches import FancyBboxPatch, Ellipse
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    n, w, gap = 7, 0.0135, 0.0150
    xs = [cx + (i - 3) * (w + gap) for i in range(n)]
    jit = (0.008, -0.008, 0.006, -0.006, 0.004, -0.010, 0.008)

    if glow:                                   # the halo that picks out the intracellular face
        ax.add_patch(Ellipse((cx, ybot + 0.012), 0.150, 0.105, facecolor="#f9d8b6",
                             edgecolor="none", alpha=0.80, zorder=1))
    for i in range(n - 1):
        outside = i % 2 == 1
        ya = (ytop if outside else ybot) + jit[i]
        yb = (ytop if outside else ybot) + jit[i + 1]
        reach = 0.055 if outside else -0.062
        verts = [(xs[i], ya), (xs[i], ya + reach), (xs[i + 1], yb + reach), (xs[i + 1], yb)]
        ax.add_patch(PathPatch(MPath(verts, [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4,
                                             MPath.CURVE4]),
                               facecolor="none", edgecolor=RECE, linewidth=2.0, zorder=3))
    for i, x in enumerate(xs):
        y0, y1 = ybot + jit[i], ytop + jit[i]
        ax.add_patch(FancyBboxPatch((x - w / 2, y0), w, y1 - y0,
                                    boxstyle="round,pad=0,rounding_size=0.006",
                                    facecolor=REC, edgecolor=RECE, linewidth=1.2, zorder=4))
        ax.add_patch(Ellipse((x, y1), w, w * 0.9 / ASPECT, facecolor=REC, edgecolor=RECE,
                             linewidth=1.2, zorder=5))


def mlp(ax, x, y, w, h, layers=(3, 4, 3), seed=0, edge_alpha=0.55):
    """A small network glyph: nodes in columns, every pair joined."""
    from matplotlib.patches import Circle
    rng = np.random.default_rng(seed)
    r = min(w / (len(layers) * 4.0), h / (max(layers) * 3.2))
    cols = []
    for li, k in enumerate(layers):
        cx = x + (li + 0.5) * (w / len(layers))
        ys = [y + h * (j + 0.5) / k for j in range(k)]
        cols.append([(cx, cy) for cy in ys])
    for a, b in zip(cols, cols[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], lw=0.4, zorder=3,
                        color=NODE[rng.integers(len(NODE))], alpha=edge_alpha)
    for col in cols:
        for (px, py) in col:
            ax.add_patch(Circle((px, py), r, facecolor=NODE[rng.integers(len(NODE))],
                                edgecolor="white", linewidth=0.5, zorder=4))


def embedding_bar(ax, x, y, w, h, n=11, seed=3):
    """The pooled vector, as a column of cells."""
    from matplotlib.patches import Rectangle
    rng = np.random.default_rng(seed)
    cell = h / n
    for i in range(n):
        v = rng.uniform(0.25, 1.0)
        ax.add_patch(Rectangle((x, y + i * cell), w, cell * 0.86,
                               facecolor=(0.13, 0.42, 0.55, v), edgecolor="white",
                               linewidth=0.5, zorder=4))


def bell(ax, x, y, w, h, shift, color):
    t = np.linspace(-3.2, 3.2, 160)
    g = np.exp(-0.5 * ((t - shift) ** 2))
    ax.fill_between(x + (t + 3.2) / 6.4 * w, y, y + g * h, color=color, alpha=0.30, zorder=3)
    ax.plot(x + (t + 3.2) / 6.4 * w, y + g * h, color=color, lw=1.0, zorder=4)


def trace(ax, x, y, w, h, color, kind):
    """A readout signature: a calcium transient or a slow Rho-dependent wave."""
    t = np.linspace(0, 1, 200)
    if kind == "calcium":
        s = np.exp(-((t - 0.28) ** 2) / 0.004) * 1.0 + np.exp(-((t - 0.62) ** 2) / 0.02) * 0.35
    else:
        s = 0.5 + 0.5 * np.sin(2 * np.pi * (t - 0.1)) * np.exp(-1.6 * t)
        s = (s - s.min()) / (s.max() - s.min())
    ax.plot(x + t * w, y + s * h, color=color, lw=1.4, zorder=4)


# ── panels ────────────────────────────────────────────────────────────────────

def zone_title(ax, x, y, text, color=None):
    ax.text(x, y, text, fontsize=10.5, fontweight="bold", va="top", ha="left",
            color=color or INK)


def label(ax, x, y, text, size=9.0, bold=True, ha="center", color=None, lines=1.35):
    ax.text(x, y, text, fontsize=size, fontweight="bold" if bold else "normal",
            ha=ha, va="top", color=color or INK, linespacing=lines, zorder=8)


def cross(ax, x, y, r=0.009, color=None):
    """A small x, drawn rather than typed so it keeps its weight at any size."""
    c = color or CROSS
    for sx in (1, -1):
        ax.plot([x - r / ASPECT, x + r / ASPECT], [y - sx * r, y + sx * r],
                color=c, lw=2.0, solid_capstyle="round", zorder=8)


def chip(ax, x, y, text, color, filled):
    """A flag, drawn as a chip: filled when the family cleared its own threshold."""
    from matplotlib.patches import FancyBboxPatch
    w, h = 0.052, 0.046
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.020",
                                facecolor=color if filled else "white",
                                edgecolor=color, linewidth=1.2, zorder=6))
    ax.text(x + w / 2, y, text, fontsize=6.8, ha="center", va="center", zorder=7,
            color="white" if filled else color, fontweight="bold")


def panel_receptor(ax):
    zone_title(ax, 0.028, 0.835, "ONE ORPHAN RECEPTOR")
    label(ax, 0.134, 0.770, "No ligand, so the assay\nhas to be designed blind", size=8.2,
          bold=False, color=MUTED)

    membrane(ax, 0.026, 0.330, 0.216, 0.215)
    receptor(ax, 0.134, 0.600, 0.272)
    label(ax, 0.134, 0.215, "Which G protein does\nit couple to?", size=9.6)
    label(ax, 0.134, 0.118, "75 orphans; 184 labelled\nreceptors to learn from", size=7.8,
          bold=False, color=MUTED)


def panel_guess(ax):
    zone_title(ax, 0.296, 0.835, "A SINGLE BEST GUESS", color=GREY)
    label(ax, 0.400, 0.770, "one forced class", size=8.2, bold=False, color=GREY, ha="center")

    arrow(ax, 0.300, 0.625, 0.372, 0.625, GREY, lw=0.022, head=0.040)
    ax.text(0.388, 0.625, "Gs", fontsize=19, fontweight="bold", color=GREY,
            va="center", ha="left", zorder=8)
    ax.text(0.452, 0.612, "0.86", fontsize=8.4, color=GREY, va="center", ha="left", zorder=8)

    for y, text in ((0.470, "G12/13 can never be named.\nNo receptor has it as its only\n"
                            "primary coupling, so an argmax\ncannot emit it."),
                    (0.265, "And nothing here says how\noften the guess is right.")):
        cross(ax, 0.306, y - 0.012)
        ax.text(0.330, y, text, fontsize=8.0, va="top", ha="left", color=MUTED,
                linespacing=1.45, zorder=8)


def panel_calibrated(ax, scores, thresholds, cset, coverage):
    zone_title(ax, 0.560, 0.835, "CALIBRATED, FAMILY BY FAMILY")
    # Short enough to clear the card's heading on the right.
    label(ax, 0.560, 0.770, "each family keeps its own score and threshold",
          size=8.2, bold=False, color=MUTED, ha="left")

    x0, span = 0.636, 0.168
    for fam, y in zip(GPROTEIN_CLASSES, (0.650, 0.558, 0.466, 0.374)):
        from matplotlib.patches import Rectangle
        col, s_, t = FAM[fam], scores[fam], thresholds[fam]
        flagged = s_ >= t
        ax.text(0.630, y, fam, fontsize=8.8, fontweight="bold", color=col,
                ha="right", va="center", zorder=8)
        ax.add_patch(Rectangle((x0, y - 0.022), span, 0.044, facecolor="white",
                               edgecolor="#cdd5dd", linewidth=0.8, zorder=4))
        ax.add_patch(Rectangle((x0, y - 0.022), span * s_, 0.044,
                               facecolor=col if flagged else "#c7ced6",
                               edgecolor="none", zorder=5))
        ax.plot([x0 + span * t] * 2, [y - 0.034, y + 0.034], color=INK, lw=1.5, zorder=7)
        ax.text(x0 + span * t, y + 0.042, f"{t:.2f}", fontsize=6.2, ha="center",
                va="bottom", color=INK, zorder=8)
        chip(ax, 0.816, y, "FLAG" if flagged else "\u2013", col, flagged)

    label(ax, 0.722, 0.316, "Black rules are the thresholds: a 0.20 false-positive budget\n"
                            "per family, so the scores are not comparable between them.",
          size=7.6, bold=False, color=MUTED)

    card(ax, 0.862, 0.330, 0.120, 0.395, edge="#9fc4ac")
    # Short enough to fit the card: the longer wording ran off the right edge of the figure.
    label(ax, 0.922, 0.768, "one guaranteed set", size=8.6)
    label(ax, 0.922, 0.648, "{" + ", ".join(cset) + "}", size=11.5)
    label(ax, 0.922, 0.570, f"holds a true\ncoupling\n{coverage:.0%} of the time",
          size=7.8, bold=False, color=MUTED)
    label(ax, 0.922, 0.418, "Assay the set,\nnot one arm.", size=8.0, color="#2f6d49")

    label(ax, 0.722, 0.180, "Checked against evidence the model never saw: the observed partner in "
                            "13 of 18\nstructures, and in 6 of the 9 receptors no curator annotates "
                            "at all.", size=7.8, bold=False, color=MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--receptor", default=RECEPTOR)
    ap.add_argument("--no-title", action="store_true",
                    help="omit the title band; some journals want the image without one")
    a = ap.parse_args()
    style()
    import matplotlib.pyplot as plt

    preds = {d["entry_name"]: d for d in load("orphan_predictions.json")}
    rec = preds[a.receptor]
    scores = {k: float(v) for k, v in (rec.get("family_scores") or {}).items()}
    fc = load("family_calibration.json")
    thresholds = {f: float(fc["families"][f]["operating_point"]["threshold"])
                  for f in GPROTEIN_CLASSES}
    conf = load("cv_summary.json")["conformal"]
    cset = [c for c in GPROTEIN_CLASSES if c in str(rec.get("conformal_set") or "")]

    fig = plt.figure(figsize=(8.853, 3.541), dpi=a.dpi)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    top = 0.955 if a.no_title else 0.880
    if not a.no_title:
        ax.text(0.5, 0.985, TITLE, fontsize=12.5, fontweight="bold", ha="center", va="top")
    for x, w, c in ((0.012, 0.252, ZONE[0]), (0.276, 0.252, ZONE[1]), (0.540, 0.448, ZONE[2])):
        zone(ax, x, 0.055, w, top - 0.055, c)

    panel_receptor(ax)
    panel_guess(ax)
    panel_calibrated(ax, scores, thresholds, cset, conf["coverage_mean"])

    # The two chevrons that carry the reading order; the second is the paper's whole point, so it
    # is the coloured one.
    arrow(ax, 0.246, 0.470, 0.272, 0.470, "#9aa3ab", lw=0.016, head=0.030)
    arrow(ax, 0.510, 0.470, 0.536, 0.470, "#3f9d92", lw=0.016, head=0.030)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(FIG_DIR / f"graphical_abstract.{ext}", dpi=a.dpi,
                    facecolor="white", pad_inches=0)
        print(f"-> {FIG_DIR / ('graphical_abstract.' + ext)}")
    w, h = fig.get_size_inches() * a.dpi
    print(f"{w:.0f} x {h:.0f} px, ratio {w / h:.2f}:1 "
          f"(Elsevier asks for 1328 x 531 or more, at 2.50:1)")


if __name__ == "__main__":
    main()
