"""
project_abstract.py — the graphical abstract: four columns, left to right.

    python project_abstract.py                  # -> outputs/figures/project_abstract.{png,pdf,tiff}
    python project_abstract.py --receptor GPR17 # the worked example, by gene or entry name
    python project_abstract.py --dpi 600

  A  the bench problem: no ligand, and the readout decides what can be seen at all
  B  how a prediction is built: the face that is read, and the models that read it
  C  what it returns: three outputs, and the panel for one receptor
  D  the evidence behind it: the report, the held-out checks, and where it is weakest

Everything is drawn here - the bilayer, the helical bundle, the heterotrimer - so the image is
original and carries no third-party material to clear.

Two things this deliberately does NOT draw, because drawing them would be a claim the project
cannot support:
  * a cryo-EM density map. The structure check uses GPCRdb's structure service, which does not
    record the method, so calling those entries cryo-EM would be invented.
  * a ribbon rendering from real coordinates. That needs a structure viewer this project does not
    ship; the helices here are a schematic bundle.

Geometry is written in INCHES and converted with fx()/fy(). The page is much wider than it is tall,
so a length given as a plain axes fraction means a different physical size in x than in y - that is
how a receptor ends up squat. Inches keep the drawings honest when the page is re-proportioned.

Sized 254 x 135 mm at 300 dpi, Arial, no border.

Every number is read from outputs/*.json (and config for the flag budget), so the picture cannot
drift from the reported numbers. The only text typed here is biology - which second messenger each
family moves - and the captions.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import GPROTEIN_CLASSES, FAMILY_FLAG_MAX_FPR
from figures import FIG_DIR, INK, MUTED, load, style

RECEPTOR = "gpr52_human"
FW, FH = 10.0, 5.31                              # inches; 254 x 135 mm

# Biology, not a pipeline output: the readout a bench builds for each family.
READOUT = {"Gs": ("↑ cAMP", "biosensor"), "Gi/o": ("↓ cAMP", "forskolin"),
           "Gq/11": ("↑ Ca2+", "calcium dye"), "G12/13": ("RhoA", "SRE reporter")}
# The model axes, named as a reader would say them rather than as the code does.
AXES = {"dl": ("Neural network", "MLP ensemble on the embeddings"),
        "lr": ("Logistic regression", "a linear model on the same vectors"),
        "maml": ("Meta-learning", "MAML adapted to the 8 nearest labelled receptors"),
        "ml": ("Gradient boosting", "XGBoost with homology features"),
        "expr": ("Tissue co-expression", "receptors with similar expression profiles")}

FAM = {"Gs": "#0f6e63", "Gi/o": "#2b4fa2", "Gq/11": "#c2660c", "G12/13": "#8e2069"}
REC, RECD = "#8e1b36", "#5f0f23"                 # receptor ribbon and its shadow
LIPID, LIPIDE, TAIL = "#e8b84b", "#c2912c", "#f7e8c4"
GBG = "#9fb4cf"
PANEL, EDGE, HEAD = "#f3f5fa", "#c7cedb", "#e6ebf4"
WARN, WARNE = "#fdf1ef", "#dfb3a8"
STEP, STEPE = "#eef2f8", "#bcc7d8"
GOOD, BAD = "#1f7a4d", "#a6342a"

T_TITLE, T_PANEL, T_BODY, T_TINY, T_MICRO = 13.0, 8.2, 6.0, 5.4, 4.9


def fx(inches):
    return inches / FW


def fy(inches):
    return inches / FH


def load_csv(name: str, hint: str) -> list:
    """figures.load reads JSON; the evidence table is a CSV, and is reported the same way."""
    import csv
    from config import OUTPUT_DIR
    p = OUTPUT_DIR / name
    if not p.exists():
        raise SystemExit(f"{p} not found. Run `{hint}` first.")
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ledger_counts() -> tuple:
    """(genuine tests, negatives, partial survivals) from the manuscript's own hypothesis ledger.

    Table 3 of PAPER_NUMBERS.md is maintained by hand - tables.py says why it cannot be generated -
    so it is counted here rather than typed, and the count moves when the table does.

    Two of the thirteen entries are not hypotheses and must not pad the denominator: the
    extracellular face is the DECLARED NEGATIVE CONTROL, which scored lowest of fourteen exactly
    as a control should, and the time-split could not be run at all because the blind set was
    empty. Eleven were genuine tests. Nor did any of them simply 'survive': the one that came
    closest survived only for the single-label output, which the per-family rebuild of Figure 4
    established. Counting '**yes' alone reported 13 and 0 - both wrong, and the second one
    silently, because the verdict wording had changed underneath it.
    """
    md = (Path(__file__).parent / "PAPER_NUMBERS.md").read_text(encoding="utf-8")
    if "## Table 3" not in md:
        raise SystemExit("PAPER_NUMBERS.md has no Table 3 (the hypothesis ledger) to count.")
    block = md[md.index("## Table 3"):]
    rows = [l.lower() for l in block.splitlines()
            if l.startswith("|") and "---" not in l and l.count("|") >= 4][1:]
    control = sum(1 for r in rows if "control should" in r or "as a control" in r)
    untested = sum(1 for r in rows if "not testable" in r or "could not be run" in r)
    partial = sum(1 for r in rows if "**partly" in r)
    genuine = len(rows) - control - untested
    return genuine, genuine - partial, partial


def collect(receptor: str) -> dict:
    cv, fc = load("cv_summary.json"), load("family_calibration.json")
    preds = {d["entry_name"]: d for d in load("orphan_predictions.json")}
    by_gene = {str(d.get("gene", "")).upper(): d for d in preds.values()}
    rec = preds.get(receptor) or by_gene.get(receptor.upper())
    if rec is None:
        raise SystemExit(f"{receptor} is not in outputs/orphan_predictions.json. "
                         f"Try a gene symbol such as {', '.join(sorted(by_gene)[:6])}")
    ok = [d for d in preds.values() if d.get("status") == "predicted"]

    def flags_of(d):
        f = d.get("family_candidates")
        return [x for x in (f.split("|") if isinstance(f, str) else list(f or [])) if x]

    sv, gv, ev = (load("structure_validation.json"), load("orphan_gtopdb_validation.json"),
                  load("external_validation.json"))
    top1, silent = sv["sources"]["model top-1"], sv["model_where_gtopdb_silent"]
    fw = load("fusion_weights.json")
    tot = sum(v for v in fw.values() if v > 0) or 1.0
    single = cv["single_primary_counts"]
    st = cv["homology_strata"]["dl"]["strata"]
    n_lab = int(cv["n_labelled"])
    return {
        "n_labelled": n_lab, "n_orphans": len(ok), "n_total": n_lab + len(ok),
        "n_multi": n_lab - sum(single.values()),      # no single primary = several partners
        "not_top1": cv["not_top1_predictable"][0],
        "repr": cv["representation"], "esm": cv["esm_model"],
        "flags": {c: sum(c in flags_of(d) for d in ok) for c in GPROTEIN_CLASSES},
        "n_unflagged": sum(not flags_of(d) for d in ok),
        "thresholds": {c: fc["families"][c]["operating_point"]["threshold"]
                       for c in GPROTEIN_CLASSES},
        "precision": {c: fc["families"][c]["operating_point"]["precision"]
                      for c in GPROTEIN_CLASSES},
        "lift": {c: fc["families"][c]["operating_point"]["precision"]
                 / fc["families"][c]["reliability"]["base_rate"] for c in GPROTEIN_CLASSES},
        "coverage": cv["conformal"]["coverage_mean"], "target": cv["conformal"]["target"],
        "set_size": cv["conformal"]["mean_set_size"],
        "weights": {k: max(fw.get(k, 0.0), 0.0) / tot for k in AXES},
        "example": {"gene": rec.get("gene") or rec["entry_name"],
                    "cset": [c for c in GPROTEIN_CLASSES
                             if c in str(rec.get("conformal_set") or "")],
                    "flags": flags_of(rec), "top1": rec["predicted_class"],
                    "tier": rec["tier"], "near": rec["ml_output"]["nearest_neighbor"],
                    "near_sim": rec["ml_output"]["neighbor_sim"]},
        # counts, not rates: the panel draws receptors, so each rate is turned back into the
        # number of receptors it was computed from
        "checks": [("a complex structure in the PDB — the partner is observed",
                    top1["agree"], top1["n_comparable"]),
                   ("a curated transducer in Guide to Pharmacology",
                    round(gv["strict_hit"] * gv["n"]), gv["n"]),
                   ("a detection in a published coupling assay",
                    round(ev["overall"]["strict_hit"] * ev["overall"]["n"]), ev["overall"]["n"])],
        "silent": (silent["agree"], silent["n"]),
        "gto_shared": gv.get("n_with_assay_data"),
        "strata": [("a close labelled relative", st["near_half"]),
                   ("in between", st["far_half"]),
                   ("no close relative", st["hardest_quartile"])],
        "ledger": ledger_counts(),
    }


# ── primitives ────────────────────────────────────────────────────────────────

def circle(ax, x, y, r_in, **kw):
    """r_in in inches, so it is round whatever the page proportions are."""
    from matplotlib.patches import Ellipse
    ax.add_patch(Ellipse((x, y), 2 * fx(r_in), 2 * fy(r_in), **kw))


def box(ax, x, y, w, h, radius=0.004, **kw):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", **kw))


def bilayer(ax, x0, x1, ymid, h_in):
    """Two leaflets of head groups with their tails facing inwards."""
    from matplotlib.patches import Rectangle
    h = fy(h_in)
    top, bot = ymid + h / 2, ymid - h / 2
    ax.add_patch(Rectangle((x0, bot), x1 - x0, h, facecolor=TAIL, edgecolor="none", zorder=1))
    r = 0.030
    for x in np.arange(x0 + fx(r), x1, 2.05 * fx(r)):
        ax.plot([x, x], [top - fy(r), ymid + fy(0.02)], color=LIPIDE, lw=0.35, zorder=2)
        ax.plot([x, x], [bot + fy(r), ymid - fy(0.02)], color=LIPIDE, lw=0.35, zorder=2)
        circle(ax, x, top, r, facecolor=LIPID, edgecolor=LIPIDE, linewidth=0.35, zorder=3)
        circle(ax, x, bot, r, facecolor=LIPID, edgecolor=LIPIDE, linewidth=0.35, zorder=3)


def receptor(ax, cx, ymid, memh_in, gap_in=0.150, hw_in=0.098, out_in=0.160, reach_in=0.125,
             h8=True, z=5):
    """Seven helices joined by their loops, drawn the way the application draws them.

    The loops are what make this read as a GPCR rather than a row of tubes, and they alternate the
    way the protein does: TM1-TM2 inside, TM2-TM3 outside, and so on. Helix 8 lies along the
    membrane at the cytoplasmic end."""
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    top = ymid + fy(memh_in / 2 + out_in)
    bot = ymid - fy(memh_in / 2 + out_in)
    jit = [fy(v) for v in (0.05, -0.05, 0.035, -0.035, 0.025, -0.06, 0.05)]
    xs = [cx + (i - 3) * fx(gap_in) for i in range(7)]
    ys = [(top + j, bot + j * 0.3) for j in jit]
    for i in range(6):                        # loops first, so the helices cover their ends
        outside = i % 2 == 1                  # ICL1, ECL1, ICL2, ECL2, ICL3, ECL3
        ya = ys[i][0] if outside else ys[i][1]
        yb = ys[i + 1][0] if outside else ys[i + 1][1]
        rr = fy(reach_in) if outside else -fy(reach_in)
        verts = [(xs[i], ya), (xs[i], ya + rr), (xs[i + 1], yb + rr), (xs[i + 1], yb)]
        ax.add_patch(PathPatch(MPath(verts, [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4,
                                             MPath.CURVE4]),
                               facecolor="none", edgecolor=RECD, lw=0.9, zorder=z))
    for x, (ytop, ybot) in zip(xs, ys):
        box(ax, x - fx(hw_in) / 2, ybot, fx(hw_in), ytop - ybot, radius=fx(hw_in) / 2,
            facecolor=REC, edgecolor=RECD, linewidth=0.9, zorder=z + 1)
    if h8:
        box(ax, xs[-1] + fx(0.05), ys[-1][1] - fy(0.03), fx(0.30), fy(0.10), radius=fx(0.05),
            facecolor=REC, edgecolor=RECD, linewidth=0.9, zorder=z + 1)


def gprotein_pill(ax, x, y, w, h, fam=None, name=None, solid=True, z=6):
    """Alpha in front carrying the family name, beta-gamma behind it.

    Beta and gamma travel as one obligate dimer, so they are one shape, not two; alpha is drawn in
    front because it is the only subunit this pipeline predicts."""
    col = FAM.get(fam, "#7e8ca3")
    bw, over = w * 0.60, w * 0.18
    box(ax, x + w - over, y + fy(0.015), bw, h - fy(0.03), radius=(h - fy(0.03)) / 2,
        facecolor="#e9eef6", edgecolor="#9fb0c8", linewidth=0.7, zorder=z)
    ax.text(x + w - over + bw / 2 + fx(0.02), y + h / 2, "βγ", fontsize=T_MICRO,
            color="#43536b", ha="center", va="center", zorder=z + 1)
    box(ax, x, y, w, h, radius=h / 2, facecolor=col if solid else "white", edgecolor=col,
        linewidth=1.0, zorder=z + 2)
    ax.text(x + w / 2, y + h / 2, name or fam or "Gα", fontsize=T_TINY,
            color="white" if solid else col, fontweight="bold", ha="center", va="center",
            zorder=z + 3)


def arrow(ax, x0, y0, x1, y1, color, lw=1.2, z=6):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_width=2.0,head_length=3.0",
                                 color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=z,
                                 mutation_scale=1))


def panel(ax, x, y0, w, h, letter, title):
    box(ax, x, y0, w, h, radius=0.005, facecolor=PANEL, edgecolor=EDGE, linewidth=0.8, zorder=0)
    box(ax, x, y0 + h - fy(0.26), w, fy(0.26), radius=0.005, facecolor=HEAD, edgecolor="none",
        zorder=1)
    circle(ax, x + fx(0.16), y0 + h - fy(0.13), 0.072, facecolor=INK, edgecolor="none", zorder=2)
    ax.text(x + fx(0.16), y0 + h - fy(0.13), letter, fontsize=T_MICRO, color="white",
            fontweight="bold", ha="center", va="center", zorder=3)
    ax.text(x + w / 2 + fx(0.08), y0 + h - fy(0.13), title, fontsize=T_PANEL, fontweight="bold",
            color=INK, ha="center", va="center", zorder=3)
    ax.plot([x + fx(0.10), x + w - fx(0.10)], [y0 + h - fy(0.26)] * 2, color=EDGE, lw=0.6, zorder=2)


def chip(ax, x, y, text, color, w, h):
    box(ax, x, y - h / 2, w, h, radius=h / 2, facecolor=color, edgecolor="none", zorder=4)
    ax.text(x + w / 2, y, text, fontsize=T_MICRO, color="white", fontweight="bold", ha="center",
            va="center", zorder=5)


def dots(ax, x0, y, n, filled, color, r_in=0.022, dx_in=0.050):
    for i in range(n):
        cx = x0 + i * fx(dx_in)
        if i < filled:
            circle(ax, cx, y, r_in, facecolor=color, edgecolor="none", zorder=4)
        else:
            circle(ax, cx, y, r_in, facecolor="white", edgecolor="#b6bfcd", linewidth=0.5, zorder=4)


def icon_structure(ax, x, y):
    for i in range(3):
        box(ax, x + fx(i * 0.040), y - fy(0.01), fx(0.028), fy(0.12), radius=fx(0.014),
            facecolor=REC, edgecolor=RECD, linewidth=0.4, zorder=4)
    box(ax, x - fx(0.004), y - fy(0.085), fx(0.116), fy(0.055), radius=fx(0.028), facecolor=GBG,
        edgecolor="none", zorder=4)


def icon_document(ax, x, y):
    box(ax, x, y - fy(0.085), fx(0.105), fy(0.19), radius=fx(0.014), facecolor="white",
        edgecolor="#8e9cb3", linewidth=0.6, zorder=4)
    for i in range(3):
        ax.plot([x + fx(0.022), x + fx(0.083)], [y + fy(0.065 - i * 0.05)] * 2, color="#9fb0c8",
                lw=0.5, zorder=5)


def icon_plate(ax, x, y):
    box(ax, x, y - fy(0.08), fx(0.150), fy(0.18), radius=fx(0.014), facecolor="white",
        edgecolor="#8e9cb3", linewidth=0.6, zorder=4)
    for r in range(2):
        for c in range(3):
            circle(ax, x + fx(0.038 + c * 0.038), y + fy(0.04 - r * 0.062), 0.013,
                   facecolor=FAM["Gq/11"], edgecolor="none", zorder=5)


# ── A: the bench problem ──────────────────────────────────────────────────────

def panel_problem(ax, N, x, y0, w, h):
    panel(ax, x, y0, w, h, "A", "The assay-readout bottleneck")
    cx, ymid = x + w / 2, 0.700
    bilayer(ax, x + fx(0.10), x + w - fx(0.10), ymid, 0.60)
    receptor(ax, cx, ymid, 0.60)
    circle(ax, cx, ymid + fy(0.66), 0.105, facecolor="#fdf3cf", edgecolor="#dcb94e",
           linewidth=0.6, zorder=7)
    ax.text(cx, ymid + fy(0.66), "?", fontsize=T_BODY, fontweight="bold", color="#8a6a12",
            ha="center", va="center", zorder=8)
    ax.text(x + fx(0.12), ymid + fy(0.62), "human orphan\nGPCR", fontsize=T_MICRO, color=MUTED,
            ha="left", va="center", linespacing=1.4)
    ax.text(x + w - fx(0.12), ymid + fy(0.62), "unknown\nligand", fontsize=T_MICRO, color=MUTED,
            ha="right", va="center", linespacing=1.4)

    cw = (w - fx(0.20)) / 4
    for i, c in enumerate(GPROTEIN_CLASSES):
        bx = x + fx(0.10) + i * cw
        mid = bx + (cw - fx(0.04)) / 2
        arrow(ax, cx + (i - 1.5) * fx(0.11), ymid - fy(0.50), mid, 0.562, FAM[c])
        box(ax, bx, 0.524, cw - fx(0.04), fy(0.17), radius=0.004, facecolor=FAM[c],
            edgecolor="none", zorder=4)
        ax.text(mid, 0.540, c, fontsize=T_TINY, color="white", fontweight="bold", ha="center",
                va="center", zorder=5)
        big, small = READOUT[c]
        ax.text(mid, 0.492, big, fontsize=T_TINY, color=FAM[c], fontweight="bold", ha="center",
                va="center")
        ax.text(mid, 0.464, small, fontsize=T_MICRO, color=MUTED, ha="center", va="center")

    box(ax, x + fx(0.10), 0.338, w - fx(0.20), fy(0.56), radius=0.004, facecolor=WARN,
        edgecolor=WARNE, linewidth=0.7, zorder=3)
    ax.text(cx, 0.412, "The false-negative trap", fontsize=T_TINY, fontweight="bold",
            color="#8c2f22", ha="center", va="center", zorder=4)
    ax.text(cx, 0.372, "An incompatible assay makes a truly active ligand look inactive —\n"
                       "the receptor answered in a channel nobody was recording.",
            fontsize=T_MICRO, color=INK, ha="center", va="center", linespacing=1.55, zorder=4)

    ax.text(x + fx(0.12), 0.290, "What it learns from", fontsize=T_TINY, fontweight="bold",
            color=INK, ha="left", va="center")
    facts = [f"{N['n_total']} human Class A receptors in all",
             f"{N['n_labelled']} with a curated coupling — what the model learns from",
             f"{N['n_orphans']} orphans to predict (GPR79 excluded: it encodes no protein)"]
    for i, t in enumerate(facts):
        y = 0.254 - i * fy(0.18)
        circle(ax, x + fx(0.16), y, 0.020, facecolor=FAM["Gi/o"], edgecolor="none", zorder=4)
        ax.text(x + fx(0.24), y, t, fontsize=T_MICRO, color=INK, ha="left", va="center")
    ax.text(x + fx(0.16), 0.150, f"{N['n_multi']} of the {N['n_labelled']} couple to more than one family, and no receptor\n"
                                 f"couples only to {N['not_top1']} — so one forced answer cannot describe them.",
            fontsize=T_MICRO, color=MUTED, ha="left", va="center", linespacing=1.55)


# ── B: how a prediction is built ──────────────────────────────────────────────

def panel_build(ax, N, x, y0, w, h):
    panel(ax, x, y0, w, h, "B", "Representation and model ensemble")
    cx, ymid = x + w / 2, 0.715
    bilayer(ax, x + fx(0.10), x + w - fx(0.10), ymid, 0.54)
    receptor(ax, cx - fx(0.18), ymid, 0.54, gap_in=0.135, hw_in=0.090, out_in=0.145,
             reach_in=0.115)
    box(ax, cx - fx(0.62), ymid - fy(0.44), fx(0.88), fy(0.20), radius=0.004,
        facecolor="#f7ccd4", edgecolor="#cf6a81", linewidth=0.7, zorder=4)
    gprotein_pill(ax, cx + fx(0.32), ymid - fy(0.42), fx(0.52), fy(0.17), name="Gα")
    ax.text(x + fx(0.12), ymid + fy(0.40), "extracellular", fontsize=T_MICRO, color=MUTED,
            ha="left", va="center")
    ax.text(x + fx(0.12), ymid - fy(0.40), "intracellular", fontsize=T_MICRO, color=MUTED,
            ha="left", va="center")
    ax.text(cx - fx(0.18), ymid - fy(0.62), f"{N['repr']}", fontsize=T_MICRO, fontweight="bold",
            color="#9c2743", ha="center", va="center")
    ax.text(cx - fx(0.18), ymid - fy(0.78), "the only part the model reads", fontsize=T_MICRO,
            color=MUTED, ha="center", va="center")

    steps = [("the receptor's amino-acid sequence", None),
             (f"{N['esm']} reads it", "a protein language model"),
             (f"pooled over {N['repr']}", "the intracellular face only")]
    for i, (text, sub) in enumerate(steps):
        yy = 0.520 - i * fy(0.30)
        box(ax, x + fx(0.14), yy - fy(0.10), w - fx(0.28), fy(0.20), radius=0.004,
            facecolor=STEP, edgecolor=STEPE, linewidth=0.6, zorder=3)
        ax.text(cx, yy + (fy(0.035) if sub else 0), text, fontsize=T_MICRO, color=INK,
                ha="center", va="center", zorder=4)
        if sub:
            ax.text(cx, yy - fy(0.055), sub, fontsize=T_MICRO, color=MUTED, ha="center",
                    va="center", zorder=4)
        if i < 2:
            arrow(ax, cx, yy - fy(0.105), cx, yy - fy(0.195), "#9aa6b8", lw=1.0)

    ax.text(x + fx(0.14), 0.368, "Four models score it, each weighted by the skill it showed",
            fontsize=T_MICRO, color=INK, ha="left", va="center")
    ax.text(x + fx(0.14), 0.344, "in family-grouped cross-validation:", fontsize=T_MICRO,
            color=INK, ha="left", va="center")
    for i, k in enumerate(("dl", "lr", "maml", "ml", "expr")):
        yy = 0.300 - i * fy(0.25)
        name, what = AXES[k]
        used = N["weights"][k] > 0
        box(ax, x + fx(0.14), yy - fy(0.095), fx(0.045), fy(0.19), radius=0.002,
            facecolor=FAM["Gi/o"] if used else "#c3cbd8", edgecolor="none", zorder=4)
        ax.text(x + fx(0.24), yy + fy(0.045), name, fontsize=T_MICRO, fontweight="bold",
                color=INK if used else MUTED, ha="left", va="center")
        ax.text(x + fx(0.24), yy - fy(0.055), what, fontsize=T_MICRO, color=MUTED, ha="left",
                va="center")
        ax.text(x + w - fx(0.14), yy, f"{N['weights'][k]:.0%}" if used else "not used",
                fontsize=T_MICRO, fontweight="bold" if used else "normal",
                color=FAM["Gi/o"] if used else MUTED, ha="right", va="center")
    ax.text(cx, 0.062, "Co-expression is the only axis independent of sequence. It scored no\n"
                       "better than chance, so the rule gives it nothing — a result, not an omission.\n"
                       "Families are held out whole: a receptor is never scored by its relatives.",
            fontsize=T_MICRO, color=MUTED, ha="center", va="center", linespacing=1.55)


# ── C: what it returns ────────────────────────────────────────────────────────

def panel_returns(ax, N, x, y0, w, h):
    panel(ax, x, y0, w, h, "C", "Calibrated per-family outputs")
    e = N["example"]
    cx = x + w / 2
    ax.text(cx, 0.800, f"{e['gene']}", fontsize=T_BODY, fontweight="bold", color=INK,
            ha="center", va="center")
    ymid = 0.720
    bilayer(ax, x + fx(0.10), x + w - fx(0.10), ymid, 0.44)
    receptor(ax, cx, ymid, 0.44, gap_in=0.115, hw_in=0.078, out_in=0.120, reach_in=0.095,
             h8=False)
    cset = e["cset"] or []
    pw, pgap = fx(0.52), fx(0.30)
    span = len(cset) * pw + (len(cset) - 1) * pgap if cset else 0
    px = cx - span / 2
    for c in cset:
        gprotein_pill(ax, px, ymid - fy(0.46), pw, fy(0.17), fam=c)
        ax.text(px + pw / 2, ymid - fy(0.60), "cannot be\nruled out", fontsize=T_MICRO,
                color=MUTED, ha="center", va="center", linespacing=1.4)
        px += pw + pgap

    ax.text(x + fx(0.12), 0.545, "Three outputs, in the order the project reports them:",
            fontsize=T_MICRO, color=INK, ha="left", va="center")
    shades = (FAM["Gi/o"], "#5a76bb", "#a7b5d1")
    tiers = [(0.510, "Per-family flags", "the primary output",
              f"one independent decision per family, at a "
              f"{FAMILY_FLAG_MAX_FPR:.2f} false-positive budget"),
             (0.318, "Conformal set", "the calibrated statement",
              f"{N['target']:.0%} target, {N['coverage']:.1%} achieved, "
              f"{N['set_size']:.2f} families wide"),
             (0.248, "Single best guess", "a convenience",
              f"one forced family; it can never name {N['not_top1']}")]
    for i, (yy, name, kind, detail) in enumerate(tiers):
        box(ax, x + fx(0.12), yy - fy(0.11), fx(0.03), fy(0.21), radius=0.001,
            facecolor=shades[i], edgecolor="none", zorder=4)
        ax.text(x + fx(0.20), yy + fy(0.045), f"{i + 1}   {name}", fontsize=T_MICRO,
                fontweight="bold", color=INK, ha="left", va="center")
        ax.text(x + fx(0.90), yy + fy(0.045), kind, fontsize=T_MICRO, color=shades[i],
                ha="left", va="center")
        ax.text(x + fx(0.20), yy - fy(0.055), detail, fontsize=T_MICRO, color=MUTED, ha="left",
                va="center")

    # the thresholds and what a flag is worth belong to the first output
    for i, c in enumerate(sorted(GPROTEIN_CLASSES, key=lambda f: N["thresholds"][f])):
        yy = 0.458 - i * fy(0.150)
        chip(ax, x + fx(0.22), yy, c, FAM[c], fx(0.42), fy(0.125))
        ax.text(x + fx(0.70), yy, f"flags at {N['thresholds'][c]:.2f}", fontsize=T_MICRO,
                color=INK, ha="left", va="center")
        ax.text(x + w - fx(0.14), yy, f"{N['precision'][c]:.0%} right, "
                                      f"{N['lift'][c]:.1f}× base rate",
                fontsize=T_MICRO, color=MUTED, ha="right", va="center")

    ax.text(x + fx(0.12), 0.186, "The thresholds differ widely, so a score means nothing until it\n"
                                 "is read against its own family's threshold — the scores are "
                                 "not\ncomparable between families.",
            fontsize=T_MICRO, color=MUTED, ha="left", va="center", linespacing=1.55)
    flags = ", ".join(f"{c} {N['flags'][c]}" for c in GPROTEIN_CLASSES)
    ax.text(x + fx(0.12), 0.108, f"Across all {N['n_orphans']} orphans: {flags}\n"
                                 f"({N['n_unflagged']} receptors are flagged for none).",
            fontsize=T_MICRO, color=INK, ha="left", va="center", linespacing=1.55)
    ax.text(cx, 0.048, "Assay the whole flagged set, not one guess — it survives\n"
                       "being wrong about any single family.",
            fontsize=T_MICRO, color=GOOD, fontweight="bold", ha="center", va="center",
            linespacing=1.55)


# ── D: the evidence behind it ─────────────────────────────────────────────────

def panel_evidence(ax, N, x, y0, w, h):
    panel(ax, x, y0, w, h, "D", "Held-out validation and evidence")
    e, cx = N["example"], x + w / 2
    ax.text(cx, 0.820, "Three agents gather the evidence, then it is written up:",
            fontsize=T_MICRO, color=INK, ha="center", va="center")
    agents = [("Homology", "nearest labelled\nreceptors"),
              ("Co-expression", "receptors sharing\na tissue profile"),
              ("Literature", "a PubMed search,\nwith PMIDs")]
    cw = (w - fx(0.24)) / 3
    for i, (name, what) in enumerate(agents):
        bx = x + fx(0.12) + i * cw
        box(ax, bx, 0.760, cw - fx(0.08), fy(0.17), radius=0.004, facecolor=FAM["Gi/o"],
            edgecolor="none", zorder=4)
        ax.text(bx + (cw - fx(0.08)) / 2, 0.776, name, fontsize=T_MICRO, color="white",
                fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(bx + (cw - fx(0.08)) / 2, 0.724, what, fontsize=T_MICRO, color=MUTED,
                ha="center", va="center", linespacing=1.4)
        arrow(ax, bx + (cw - fx(0.08)) / 2, 0.692, cx, 0.664, "#9aa6b8", lw=0.9)

    box(ax, x + fx(0.12), 0.470, w - fx(0.24), fy(0.95), radius=0.004, facecolor="white",
        edgecolor="#b9c3d4", linewidth=0.8, zorder=3)
    ax.text(x + fx(0.22), 0.624, f"Evidence report · {e['gene']}", fontsize=T_MICRO,
            fontweight="bold", color=INK, ha="left", va="center", zorder=4)
    ax.plot([x + fx(0.22), x + w - fx(0.22)], [0.606] * 2, color="#d7deea", lw=0.6, zorder=4)
    rows = [("Flagged families", ", ".join(e["flags"]) or "none"),
            ("Conformal set (90 %)", "{" + ", ".join(e["cset"]) + "}"),
            ("Top-1, a convenience", f"{e['top1']}, tier {e['tier']}"),
            ("Nearest labelled", f"{e['near']} ({e['near_sim']:.2f})"),
            ("Supporting evidence", "homology, co-expression, literature"),
            ("Caveats", "disagreements, and what is missing"),
            ("Conclusion", "a hypothesis; validation required")]
    for i, (k, v) in enumerate(rows):
        yy = 0.586 - i * fy(0.085)
        ax.text(x + fx(0.22), yy, k, fontsize=T_MICRO, color=MUTED, ha="left", va="center",
                zorder=4)
        ax.text(x + fx(1.00), yy, v, fontsize=T_MICRO, color=INK, ha="left", va="center",
                zorder=4)
    ax.text(cx, 0.440, "A language model writes the prose; every number in it is the pipeline's.\n"
                       "It adds none, and no figure here depends on it.",
            fontsize=T_MICRO, color=MUTED, ha="center", va="center", linespacing=1.55)

    ax.plot([x + fx(0.14), x + w - fx(0.14)], [0.396] * 2, color=EDGE, lw=0.6)
    ax.text(x + fx(0.14), 0.374, "The model was evaluated on three held-out datasets:",
            fontsize=T_MICRO, fontweight="bold", color=INK, ha="left", va="center")
    icons = (icon_structure, icon_document, icon_plate)
    for i, (says, hit, n) in enumerate(N["checks"]):
        ty = 0.334 - i * fy(0.22)
        icons[i](ax, x + fx(0.16), ty)
        ax.text(x + fx(0.40), ty + fy(0.045), f"{hit} of {n}", fontsize=T_MICRO,
                fontweight="bold", color=INK, ha="left", va="center")
        dots(ax, x + fx(0.78), ty + fy(0.045), n, hit, FAM["Gi/o"])
        ax.text(x + fx(0.40), ty - fy(0.055), says, fontsize=T_MICRO, color=MUTED, ha="left",
                va="center")
    q_hit, q_n = N["silent"]
    ax.text(x + fx(0.14), 0.198, f"{q_hit} of the {q_n} that no curator annotates at all are\n"
                                 f"still named right. The second and third sets share\n"
                                 f"{N['gto_shared']} receptors, so they are not fully independent.",
            fontsize=T_MICRO, color=INK, ha="left", va="center", linespacing=1.55)

    ax.plot([x + fx(0.14), x + w - fx(0.14)], [0.162] * 2, color=EDGE, lw=0.6)
    ax.text(x + fx(0.14), 0.142, "Where it is weakest, and what did not hold:", fontsize=T_MICRO,
            fontweight="bold", color=INK, ha="left", va="center")
    shades = ("#2b4fa2", "#7b93c6", "#c3cde2")
    short = ("a close relative", "in between", "no close relative")
    for i, (_, st) in enumerate(N["strata"]):
        bx = x + fx(0.22) + i * fx(0.68)
        box(ax, bx, 0.100, fx(0.34), fy(0.14), radius=0.003, facecolor=shades[i],
            edgecolor="none", zorder=4)
        ax.text(bx + fx(0.17), 0.113, f"{st['top1_hit']:.0%}", fontsize=T_MICRO,
                color="white" if i < 2 else INK, fontweight="bold", ha="center",
                va="center", zorder=5)
        ax.text(bx + fx(0.17), 0.074, short[i], fontsize=T_MICRO, color=MUTED,
                ha="center", va="center", linespacing=1.4)
    n_gen, n_neg, n_part = N["ledger"]
    ax.text(x + fx(0.14), 0.040,
            f"Of {n_gen} hypotheses genuinely tested, {n_neg} returned a negative and {n_part} "
            f"survived\nonly for the single-label output — all are reported, none dropped.",
            fontsize=T_MICRO, color=INK, ha="left", va="center", linespacing=1.55)


def submission_style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42})


def export(fig, dpi):
    """Exactly the size it is drawn - no tight bounding box, no padding - so the submitted file is
    the size reported below, in the formats a submission system accepts."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(FIG_DIR / f"project_abstract.{ext}", dpi=dpi, facecolor="white", pad_inches=0)
    w_in, h_in = fig.get_size_inches()
    print(f"-> {FIG_DIR / 'project_abstract.png'} (+ .pdf, .tiff)")
    print(f"   {w_in * dpi:.0f} x {h_in * dpi:.0f} px at {dpi} dpi  "
          f"({w_in * 25.4:.0f} x {h_in * 25.4:.0f} mm, {w_in / h_in:.2f}:1), Arial, no border")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--receptor", default=RECEPTOR, help="gene symbol or entry name")
    a = ap.parse_args()
    style()
    submission_style()
    import matplotlib.pyplot as plt
    N = collect(a.receptor)

    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="none", zorder=0))

    name = ax.text(0.010, 0.957, "GPCRtriage:", fontsize=T_TITLE, fontweight="bold", color=INK,
                   ha="left", va="center")
    fig.canvas.draw()                      # measure the bold half instead of guessing its width
    end = name.get_window_extent().x1 / (FW * fig.dpi)
    ax.text(end + 0.007, 0.957, "calibrated per-family G protein coupling for orphan Class A "
                                "GPCRs", fontsize=T_TITLE, color=INK, ha="left", va="center")

    cw, gap = 0.2375, 0.010
    y0, ph = 0.022, 0.900
    for i, fn in enumerate((panel_problem, panel_build, panel_returns, panel_evidence)):
        fn(ax, N, 0.010 + i * (cw + gap), y0, cw, ph)
    export(fig, a.dpi)


if __name__ == "__main__":
    main()
