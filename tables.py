"""
tables.py — manuscript tables, drawn from the artefacts the pipeline writes.

    python tables.py                      # -> outputs/tables/table1..table2  (.md)
    python tables.py --only 2

Same rule as figures.py: every value is read from outputs/*.json and nothing is typed into this
file, so a table cannot drift from the reported numbers.

  Table 1  agreement with the observed structural partner, by source, with denominators
  Table 2  per-family discrimination and the operating point the flags actually use

Table 3 of the manuscript - every hypothesis tested and its verdict - is deliberately NOT here.
Its rows come from runs that leave no single artefact (a PubMed screen, two retracted explanations,
a selection rule re-measured by nested CV), so generating it would mean typing the numbers into a
file that claims it never types numbers. It is maintained by hand in PAPER_NUMBERS.md instead.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import OUTPUT_DIR, GPROTEIN_CLASSES, FAMILY_FLAG_MAX_FPR

TAB_DIR = OUTPUT_DIR / "tables"
HINT = {"structure_validation.json": "python evaluate_structures.py",
        "cv_summary.json": "python train.py",
        "family_calibration.json": "python -m models.family_calibration"}


def load(name):
    p = OUTPUT_DIR / name
    if not p.exists():
        raise SystemExit(f"{p} not found. Run `{HINT.get(name, '')}` first.")
    return json.loads(p.read_text())


def write(stem, title, rows, header, note):
    """One markdown table, with its caption above it and its caveat below."""
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    out = [f"**{title}**", ""]
    out.append("| " + " | ".join(header) + " |")
    out.append("|" + "|".join([" --- "] * len(header)) + "|")
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    out += ["", note, ""]
    path = TAB_DIR / f"{stem}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"-> {path}")


def ci(d, key="ci95"):
    lo, hi = d[key]
    return f"[{lo:.2f}, {hi:.2f}]"


# -- Table 1 -------------------------------------------------------------------

def table1():
    """Agreement with an OBSERVED partner, which is the strongest evidence the orphans have.

    The denominators are the whole point of the table and are therefore a column of their own: the
    curator and the assays are scored only where they have something to say, the model everywhere,
    so the rates are not a ranking. The row that measures what the model adds is the last one.
    """
    sv = load("structure_validation.json")
    order = ["model top-1", "model flags", "conformal set", "GtoPdb", "assays"]
    rows = []
    for name in order:
        d = sv["sources"].get(name)
        if not d:
            continue
        rows.append([name, f"{d['agree']} of {d['n_comparable']}",
                     f"{d['rate']:.3f}", ci(d)])
    ms = sv["model_where_gtopdb_silent"]
    rows.append(["model top-1, where no curator speaks", f"{ms['agree']} of {ms['n']}",
                 f"{ms['rate']:.3f}", ci(ms)])
    write("table1_structures",
          f"Table 1. Agreement with the observed structural partner "
          f"({sv['n']} orphans in a receptor-G protein complex).",
          rows, ["source", "agreeing", "rate", "95 % CI"],
          f"Chance for a single guess is {sv['chance_single_guess']:.3f}. {sv['caveat']}")


# -- Table 2 -------------------------------------------------------------------

def table2():
    """Discrimination and the operating point, side by side, because neither is readable alone.

    A flag's precision says how often it is right; its enrichment says how much being right is
    worth. Gi/o is the most precise flag in the table and the least informative, and the two
    columns are adjacent so that nobody quotes one without the other.
    """
    summary = load("cv_summary.json")
    cv = summary["multilabel"]["families"]
    prim = summary["class_counts"]
    fc = load("family_calibration.json")
    sweep = fc["fpr_sweep"].get(str(FAMILY_FLAG_MAX_FPR)) or \
        fc["fpr_sweep"].get(f"{FAMILY_FLAG_MAX_FPR:g}") or {}
    rows = []
    for fam in GPROTEIN_CLASSES:
        if fam not in cv:
            continue
        m, op = cv[fam], fc["families"][fam]["operating_point"]
        sw = sweep.get(fam, {})
        nest = fc["nested"]["families"].get(fam, {})
        rows.append([
            fam, str(m["n_pos"]), f"{m['prevalence']:.3f}",
            f"{m['auroc']:.3f}", f"{m['auroc_null95']:.3f}", f"{m['ap']:.3f}",
            f"{op['threshold']:.2f}", f"{op['tpr']:.3f}", f"{op['fpr']:.3f}",
            f"{op['precision']:.3f}", f"{sw.get('enrichment', float('nan')):.2f}",
            str(op["n_flagged"]),
            f"{nest['raw']['ece']:.3f} / {nest['calibrated']['ece']:.3f}" if nest else "-",
        ])
    write("table2_families",
          "Table 2. Per-family discrimination, calibration and the operating point in use.",
          rows,
          # Thirteen columns do not fit a portrait page at a readable size, so the headers are
          # abbreviated and the caption expands them. Keep them short if you add a column.
          ["family", "n pos", "prev.", "AUROC", "null", "AP",
           "thresh.", "TPR", "FPR", "prec.", "enrich.", "flags",
           "ECE raw / cal."],
          f"Columns, in order: positives, prevalence, AUROC, the 95th percentile of the permutation "
          f"null, average precision, the flag threshold, true- and false-positive rate at it, "
          f"precision, enrichment over the base rate, the number of orphans flagged, and expected "
          f"calibration error before and after isotonic calibration. "
          f"'n pos' counts every receptor for which the family is a positive in the label matrix "
          f"the per-family heads are trained on: a GtoPdb primary or secondary annotation, or "
          f"detection by at least two independent laboratories in the experimental tier. It is "
          f"deliberately not the primary-class count quoted elsewhere "
          f"({', '.join(f'{k} {v}' for k, v in prim.items())}), and the gap is largest for G12/13 "
          f"because it is almost never a receptor's primary coupling. "
          f"Out-of-fold, family-grouped CV on {fc['n_receptors']} labelled receptors. The scores "
          f"are comparable across families as probabilities; the thresholds are not, each being "
          f"chosen under a {FAMILY_FLAG_MAX_FPR:g} false-positive budget against its own family's "
          f"prevalence, so read a score against the threshold in its own row. "
          f"ECE is from the nested run, where the isotonic fit lives inside the inner folds.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, choices=[1, 2], help="write a single table")
    a = ap.parse_args()
    for i, fn in ((1, table1), (2, table2)):
        if a.only in (None, i):
            fn()


if __name__ == "__main__":
    main()
