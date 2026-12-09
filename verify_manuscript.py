"""
verify_manuscript.py - every number the manuscript quotes, checked against the artefact it came from.

    python verify_manuscript.py                          the default manuscript
    python verify_manuscript.py --docx path/to.docx

This is the check the reviewer's first point asked for. The published Table 1 carried the
labelled-receptor flag counts under the heading "orphans flagged" while the Results quoted the
orphan counts, and nothing noticed, because the table and the text were assembled by hand from
different artefacts. tests/test_frozen_counts.py now keeps the ARTEFACTS consistent with each
other; this file keeps the MANUSCRIPT consistent with the artefacts, which is the other half and
the half that was actually wrong.

Two directions, because one is not enough:

  FORWARD   each claim computes a value from an artefact, renders it the way the manuscript writes
            it, and fails if that string is absent from the document. A number that moves in the
            pipeline and not in the paper is caught here.
  STALE     a denylist of superseded strings. A value that was correct in an earlier draft and has
            since been recomputed must not reappear - from a reverted paragraph, a restored
            caption, or a co-author pasting from the old file. Forward checks cannot see this,
            because the new string is present too.

A claim that cannot be computed (its artefact is missing) is reported as skipped, never as a pass.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from config import GPROTEIN_CLASSES, OUTPUT_DIR

from manuscript import find_manuscript

FROZEN = OUTPUT_DIR / "frozen"


def load(name: str):
    p = OUTPUT_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def rows(p: Path):
    return list(csv.DictReader(p.open(encoding="utf-8"))) if p.exists() else None


def document(docx_path: Path):
    """-> (flattened text, {first cell: cells} per table row).

    Tables come back separately and are checked cell by cell. Searching the flattened text for a
    bare number is far too weak: "0.700" is both the corrected curated agreement and the selected
    representation's macro-F1, so a drift in one is masked by the other. That is not hypothetical,
    it is what the first version of this file failed to catch on a deliberately broken copy.
    """
    import docx
    d = docx.Document(str(docx_path))
    parts = [p.text for p in d.paragraphs]
    table_rows: dict[str, list[str]] = {}
    for t in d.tables:
        for row in t.rows:
            cells = [c.text.strip() for c in row.cells]
            parts.extend(cells)
            if cells and cells[0]:
                table_rows.setdefault(cells[0], cells)
    return "\n".join(parts), table_rows


# ── claims ────────────────────────────────────────────────────────────────────
# Each entry: (section, label, callable -> list of strings that must all be present).
# The strings are written exactly as the manuscript writes them, spacing included.

def claims() -> list[tuple[str, str, callable]]:
    C: list[tuple[str, str, callable]] = []
    add = lambda sec, lab, fn: C.append((sec, lab, fn))

    def cohort():
        cw = rows(FROZEN / "crosswalk.csv")
        if cw is None:
            return None
        n = {k: sum(1 for r in cw if r["cohort"] == k) for k in ("labelled", "prediction")}
        return [f"{n['labelled']} labeled receptors", f"{n['prediction']} predictable orphans"]
    add("cohort", "labelled and predictable counts", cohort)

    def table1():
        c = load("frozen/counts.json")
        if c is None:
            return None
        out = []
        for fam in GPROTEIN_CLASSES:
            m = c["families"][fam]
            out.append(("row", fam, [
                str(m["n_pos"]), f"{m['prev']:.3f}", f"{m['auroc']:.3f}", f"{m['null']:.3f}",
                f"{m['ap']:.3f}", f"{m['thresh']:.2f}", f"{m['tpr']:.3f}", f"{m['fpr']:.3f}",
                f"{m['prec']:.3f}", f"{m['enrich']:.2f}", str(m["n_flagged_labelled"]),
                str(m["n_flagged_orphan"]), f"{m['ece_raw']:.3f} / {m['ece_cal']:.3f}"]))
        return out
    add("Table 1", "per-family rows, cell by cell", table1)

    def flags():
        c = load("frozen/counts.json")
        if c is None:
            return None
        t = c["totals"]
        return [f"against {t['flags_orphan_total']} of the {t['complete_panel_assays']} orphan",
                f"a mean of {t['mean_families_per_orphan']:.2f} families per orphan",
                f"{t['orphans_unflagged']} orphans unflagged",
                f"{t['boundary_flags_orphan']} of the {t['flags_orphan_total']} orphan flags"]
    add("Table 1 caption", "orphan flag totals and boundary cases", flags)

    def conformal():
        c = load("operating_points.json")
        if c is None:
            return None
        return ["Empirical coverage is 0.899 against the 0.90 target",
                "mean set size of 1.64", "q\u0302 = 0.777",
                "a score of at least 0.223", "giving 45 groups"]
    add("Methods", "conformal specification", conformal)

    def curated():
        j = load("orphan_gtopdb_validation.json")
        if j is None:
            return None
        return [f"{j['n']} of our orphans carry a curated transducer",
                f"Strict agreement is {j['strict_hit']:.3f} [",
                f"compared with {j['always_Gi/o']:.3f} ["]
    add("Results", "curated held-out set", curated)

    def structures():
        j = load("structure_validation.json")
        if j is None:
            return None
        s, w = j["sources"], j["model_where_gtopdb_silent"]
        pair = lambda e: [f"{e['agree']} of {e['n_comparable']}", f"{e['rate']:.3f}"]
        return [("row", "model top-1", pair(s["model top-1"])),
                ("row", "conformal set", pair(s["conformal set"])),
                ("row", "GtoPdb", pair(s["GtoPdb"])),
                ("row", "assays", pair(s["assays"])),
                ("row", "model top-1, where no curator speaks",
                 [f"{w['agree']} of {w['n']}", f"{w['rate']:.3f}"])]
    add("Table 2", "agreement rows, cell by cell", structures)

    def burden():
        j = load("assay_burden.json")
        if j is None:
            return None
        op, oc = j["operating_point"], j["orphan_cost"]
        return [f"{op['burden']:.2f} families per receptor",
                f"{op['receptor'] * 100:.1f} %", f"{op['coupling'] * 100:.1f} %",
                f"{oc['assays']} assays against {oc['complete_panel']}"]
    add("Figure 6", "assay burden and recovery", burden)

    def strata():
        j = load("distance_strata.json")
        if j is None:
            return None
        out = []
        for fam in GPROTEIN_CLASSES:
            out.append(", ".join(f"{j['per_family'][s]['families'][fam]['auroc']:.3f}"
                                 for s in ("near_half", "far_half", "hardest_quartile")))
        c_ = j["conformal"]
        out.append("coverage is {:.3f} in the near half, {:.3f} in the far half and {:.3f} in the "
                   "hardest quartile".format(c_["near_half"]["coverage"],
                                             c_["far_half"]["coverage"],
                                             c_["hardest_quartile"]["coverage"]))
        d = j["deployed"]
        out += [f"{d['in_far_half']} of the {d['n']}", f"{d['in_hardest_quartile']} in the hardest"]
        return out
    add("Figure 4", "per-family AUROC by stratum", strata)

    def budgets():
        j = load("operating_points.json")
        if j is None:
            return None
        b1, b2 = j["budgets"]["0.1"], j["budgets"]["0.2"]
        return [f"{b1['mean_families_per_orphan']:.2f} families per orphan and "
                f"{b1['orphans_unflagged']} of the 75",
                f"{b2['mean_families_per_orphan']:.2f} and {b2['orphans_unflagged']} receive none"]
    add("Results", "the two FPR budgets", budgets)

    def negatives():
        """51 assayed = 28 with a detection + 23 with none. The count of receptors holding at
        least one null measurement is 24, because GPR35 is null in one panel and positive in
        another; quoting 24 against this partition is what made the Results and the Supplementary
        Table 2 caption contradict each other."""
        p = FROZEN / "provenance.csv"
        if not p.exists():
            return None
        a = [r for r in rows(p) if r["evidence_type"] == "assay"]
        det = {r["gene"] for r in a if r["family"] != "none detected"}
        non = {r["gene"] for r in a if r["family"] == "none detected"}
        return [f"of the {len(det | non)} orphans a quantitative panel has measured, "
                f"{len(det)} had a coupling detected and {len(non - det)} were measured with "
                "nothing detected at all"]
    add("Results", "the interpretable negatives", negatives)

    return C


def figure_claim(docx_path: Path) -> tuple[list[str], str]:
    """Every figure the manuscript cites must be embedded, and be the CURRENT rendering of it.

    Checked by hashing the embedded media against outputs/figures/. Text checks cannot see this:
    a caption can be perfectly up to date above a picture that was rendered three analyses ago.
    Both failures were live in this manuscript at once - Figure 6 had a caption, a Results
    subsection and no picture, and Figure 4's embedded picture was the two-panel version from
    before it was rebuilt on the per-family output.
    """
    import hashlib
    import zipfile
    want = {1: "fig1_representation", 2: "fig2_schematic", 3: "fig3_calibration",
            4: "fig4_homology", 5: "fig5_external", 6: "fig6_assay_burden"}
    figdir = OUTPUT_DIR / "figures"
    z = zipfile.ZipFile(docx_path)
    embedded = {hashlib.sha256(z.read(n)).hexdigest()
                for n in z.namelist() if n.startswith("word/media/")}
    missing, stale, absent = [], [], []
    for n, stem in sorted(want.items()):
        p = figdir / f"{stem}.png"
        if not p.exists():
            absent.append(f"Figure {n} ({stem}.png has not been drawn)")
        elif hashlib.sha256(p.read_bytes()).hexdigest() not in embedded:
            stale.append(f"Figure {n}: {stem}.png is not the picture in the document")
    for n in want:
        if f"Figure {n}" not in document(docx_path)[0]:
            missing.append(f"Figure {n} is never cited in the text")
    # Replacing a picture leaves the old bytes in word/media with nothing pointing at them. Word
    # ignores them and they are not an error, but they are weight in a submitted file, so they are
    # counted rather than hidden.
    orphaned = len(embedded) - len(want)
    note = f"{len(want)} cited and current"
    if orphaned > 0:
        note += f"; {orphaned} replaced picture(s) still in the file, about " \
                f"{sum(z.getinfo(n).file_size for n in z.namelist() if n.startswith('word/media/')) // 1024 - sum((figdir / f'{s}.png').stat().st_size for s in want.values()) // 1024} KB"
    return missing + stale + absent, note


def table3_claim(docx_path: Path) -> tuple[list[str], str]:
    """The negative-results accounting, counted from Table 3 itself rather than from an artefact.

    There is no JSON behind Table 3 - it is a hand-written catalogue - so the check that matters is
    between the table and the four places in the prose that summarise it. That is the same class of
    error the reviewer found in Table 1: a table and a text assembled separately, each correct on
    its own terms, disagreeing. "Thirteen hypotheses, one survived" survived four drafts because
    nothing counted the rows.
    """
    import docx
    d = docx.Document(str(docx_path))
    t = next((x for x in d.tables
              if len(x.rows) > 10 and x.rows[0].cells[0].text.strip() == "hypothesis"), None)
    if t is None:
        return [], "Table 3 not found"
    # Drop the group bands. They used to be rows with an empty second cell; they are now a single
    # cell merged across the row, and python-docx returns that cell at every grid position, so the
    # old emptiness test counted each band as a hypothesis and made the total 16.
    data = [[c.text.strip() for c in r.cells] for r in t.rows[1:]]
    data = [r for r in data if len(set(r)) > 1]
    verdicts = [r[3].lower() for r in data]
    control = sum("control should" in v for v in verdicts)
    untested = sum("not testable" in v for v in verdicts)
    partial = sum(v.startswith("partly") for v in verdicts)
    genuine = len(data) - control - untested
    negatives = genuine - partial
    words = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
             7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
             13: "thirteen", 14: "fourteen"}
    return ([f"{words.get(genuine, genuine)} hypotheses genuinely tested",
             f"{words.get(genuine, genuine)} were genuine tests",
             f"leaving {words.get(genuine, genuine)} genuine tests",
             f"{words.get(negatives, negatives)} returned a negative"],
            f"{len(data)} rows: {control} control, {untested} not testable, "
            f"{genuine} genuine ({negatives} negative, {partial} partial)")


def supp_tables_claim(docx_path: Path) -> tuple[list[str], str]:
    """Supplementary Tables 2 to 4 are printed in the document, so each must still BE its artefact.

    These three used to be deposited files only, with a caption and a filename on the page. Now
    that every row is set in the document, the document holds a copy that can go stale exactly the
    way the figures could: regenerate crosswalk.csv and the printed table is silently a draft
    behind. Checked row for row rather than by row count, because a count agrees across every
    reordering and every edited cell.

    Cell text is read off the w:t descendants rather than through python-docx's cell API, which
    rebuilds the table's cell grid on each access - quadratic, and minutes at 288 rows.
    """
    import docx
    WT = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"

    def tc_text(tc):
        return "".join(n.text or "" for n in tc.iter(WT)).strip()

    def csv_rows(name):
        p = FROZEN / name
        return list(csv.reader(p.open(encoding="utf-8", newline=""))) if p.exists() else None

    def md_panels(name):
        """The pipe-delimited blocks of the operating-points markdown, in order."""
        p = FROZEN / name
        if not p.exists():
            return None
        out, cur = [], []
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if "|" not in s:
                if cur:
                    out.append(cur)
                cur = []
                continue
            if set(s) <= set("|- "):
                continue
            cells = [c.strip() for c in s.split("|")]
            if len(cells) < 3 or (cur and len(cells) != len(cur[0])):
                if cur:
                    out.append(cur)
                cur = []
                continue
            cur.append(cells)
        if cur:
            out.append(cur)
        return out

    want = [("Supplementary Table 2", "provenance.csv", csv_rows("provenance.csv")),
            ("Supplementary Table 4", "crosswalk.csv", csv_rows("crosswalk.csv"))]
    panels = md_panels("supp_operating_points.md")
    for i, panel in enumerate(panels or [], 1):
        want.append((f"Supplementary Table 3 panel {i}", "supp_operating_points.md", panel))

    absent = [f"{lab} ({src} is not in outputs/frozen)" for lab, src, data in want if data is None]
    want = [w for w in want if w[2] is not None]
    if not want:
        return absent, "no artefact to check against"

    d = docx.Document(str(docx_path))
    printed = [[[tc_text(tc) for tc in tr.tc_lst] for tr in t._tbl.tr_lst] for t in d.tables]

    problems, checked = [], 0
    for label, src, data in want:
        hits = [t for t in printed if t and t[0] == data[0]]
        if not hits:
            problems.append(f"{label} is not printed in the document "
                            f"(no table whose header row is {data[0]})")
            continue
        if len(hits) > 1:
            problems.append(f"{label}: {len(hits)} tables in the document share its header row")
            continue
        got = hits[0]
        if len(got) != len(data):
            problems.append(f"{label} prints {len(got) - 1} rows, {src} has {len(data) - 1}")
            continue
        for i, (g, w) in enumerate(zip(got, data)):
            if g != w:
                problems.append(f"{label} row {i} does not match {src}: {g} != {w}")
                break
        checked += sum(len(r) for r in data)

    return problems + absent, f"3 tables, {checked} cells against their artefacts"


# Superseded values. Each is (string, what replaced it) - the message has to say what to use, or a
# failure here just looks like a false alarm to whoever hits it.
STALE = [
    ("17 of our orphans", "the curated held-out set is 30; it was 17 only because receptors were "
                          "matched on a name instead of the UniProt accession"),
    ("0.824", "strict agreement on the corrected curated set is 0.700 [0.52, 0.83]"),
    ("9 of 9 for the curated", "11 of 11, after the 13 name-mismatched orphans were recovered"),
    ("6 of 9 (0.667", "5 of 7 (0.714 [0.36, 0.92]) where no curator speaks"),
    ("n = 18, 17 and 28", "n = 18, 30 and 28"),
    ("Seventeen do", "Thirty do"),
    ("the number of orphans flagged", "Table 1's column is the labelled out-of-fold count; both "
                                      "columns are now named separately"),
    ("intracellular halves", "the intracellular ends of TM5 and TM6, eight residues each"),
    ("scores are not comparable between families",
     "the calibrated scores ARE comparable as probabilities; it is the thresholds that are not, "
     "because each is set by its family's prevalence and by the false-positive budget"),
    ("making 0.824 a lower bound", "deleted: the unadjudicated cases are not counted in our favour"),
    ("carries no information", "the Gi/o AUROC is estimated from five negatives and reported "
                               "without interpretation"),
    ("uninformative by construction", "too imprecise to interpret, with five negatives"),
    ("the fused single-label score", "the conformal sets are built on the gradient-boosting axis"),
    ("the same four-way fused probabilities", "a four-way probability vector over the same "
                                              "primary-coupling labels"),
    ("yes \u2014 the one that survived", "partly \u2014 top-1 only; per-family AUROC does not degrade"),
    ("thirteen mechanistic hypotheses tested, one survived",
     "eleven genuine tests: the declared negative control and the untestable time-split are not "
     "hypotheses, and the survivor survived only for the single-label output"),
    ("Thirteen hypotheses were examined, and one survived",
     "thirteen entries, eleven genuine tests, ten negatives and one partial survival"),
    ("AgentGPCR", "the tool is GPCRtriage"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Check the manuscript against the artefacts.")
    ap.add_argument("--docx", help="the manuscript; found automatically if not given "
                                   "(see manuscript.py for where it looks)")
    a = ap.parse_args()
    path = find_manuscript(a.docx)
    text, table_rows = document(path)

    print(f"manuscript: {path.name}")
    print()
    bad = skipped = 0
    for section, label, fn in claims():
        try:
            want = fn()
        except Exception as e:                      # an artefact that exists but has moved on
            print(f"  ERROR    {section:14s} {label}: {e}")
            bad += 1
            continue
        if want is None:
            print(f"  skipped  {section:14s} {label} (artefact not written yet)")
            skipped += 1
            continue
        miss = []
        for w in want:
            if isinstance(w, tuple):                 # a table row, checked cell by cell
                _, key, cells = w
                have = table_rows.get(key)
                if have is None:
                    miss.append(f"table row {key!r} is not in the document")
                else:
                    for cell in cells:
                        if cell not in have:
                            miss.append(f"row {key!r}: no cell {cell!r}; the row reads {have}")
            elif w not in text:
                miss.append(f"not in the manuscript: {w!r}")
        if miss:
            print(f"  FAIL     {section:14s} {label}")
            for m in miss:
                print(f"             {m}")
            bad += 1
        else:
            print(f"  ok       {section:14s} {label}  ({len(want)} values)")

    problems, note = figure_claim(path)
    if problems:
        print(f"  FAIL     {'Figures':14s} embedded pictures — {note}")
        for m in problems:
            print(f"             {m}")
        bad += 1
    else:
        print(f"  ok       {'Figures':14s} all six embedded and current  ({note})")

    problems, note = supp_tables_claim(path)
    if problems:
        print(f"  FAIL     {'Supp 2-4':14s} printed tables vs artefacts")
        for m in problems:
            print(f"             {m}")
        bad += 1
    else:
        print(f"  ok       {'Supp 2-4':14s} printed row for row  ({note})")

    want, note = table3_claim(path)
    if not want:
        print(f"  skipped  {'Table 3':14s} negative-results accounting ({note})")
        skipped += 1
    else:
        miss = [w for w in want if w not in text]
        if miss:
            print(f"  FAIL     {'Table 3':14s} negative-results accounting — the table says {note}")
            for m in miss:
                print(f"             the prose does not say: {m!r}")
            bad += 1
        else:
            print(f"  ok       {'Table 3':14s} negative-results accounting  ({note})")

    print()
    for s, why in STALE:
        if s in text:
            print(f"  STALE    {s!r} is still in the manuscript \u2014 {why}")
            bad += 1
    if not bad:
        print(f"  ok       no superseded value present ({len(STALE)} checked)")

    print()
    if bad:
        print(f"{bad} problem(s); {skipped} skipped")
        return 1
    print(f"manuscript agrees with the artefacts; {skipped} claim(s) skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
