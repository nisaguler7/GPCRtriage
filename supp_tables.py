"""Print Supplementary Tables 2 to 4 as page tables, the way Supplementary Table 1 is printed.

The section currently says these three "are data files rather than page tables". That was a
concession, not a decision: a reader assessing the cohort rule, or the provenance of one piece of
evidence, cannot open a CSV from the page they are reading. Every row is set here, and the
deposited files stay as the machine-readable copy.

Formatting is taken from Supplementary Table 1 rather than invented: its tblPr is copied verbatim
(rule above and below, no inside rules, fixed layout, centred, 40/80 cell margins) and its header
cell is reproduced - bold, F2F2F2 shading, a hairline under the header row. Only the point size
differs, because four columns at 11 pt and twelve columns at 7 pt are the same decision about
fitting the text block. The header row is marked as repeating, so the twelve columns keep their
headings across the page breaks that 199 and 287 rows force.

Column widths are proportional to each column's own widest cell within the 8928 dxa the model
table occupies, with a floor so a narrow column still holds its heading.

Every cell is asserted against its source artefact after the build, so a table that has drifted
from the file it claims to print fails here rather than in proof.
"""
import copy
import csv
import sys
from pathlib import Path

import docx
from docx.oxml.ns import qn
from docx.shared import Pt
from docx.table import _Cell
from docx.text.paragraph import Paragraph

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))
from manuscript import find_manuscript
FROZEN = Path("outputs/frozen")
GRID_TOTAL = 8928          # dxa, the width Supplementary Table 1 occupies

INTRO_OLD = ("These three tables are data files rather than page tables and are provided with the "
             "deposit; each is named below with the file it is supplied as. Supplementary Table 1 "
             "above is unchanged.")
INTRO_NEW = ("Each of the three tables below is printed in full, and each is also deposited as a "
             "machine-readable file named under its caption. Supplementary Table 1 above is "
             "unchanged.")


def md_tables(path):
    """Every pipe-delimited block in the markdown, with the ## heading that precedes it.

    Two lines look like table rows and are not: the ``--- | ---`` rule under each header, which
    must not flush the block it belongs to, and the trailing caption, which also contains a pipe.
    A row therefore has to carry at least three cells and agree with the cell count of the line
    that opened its block.
    """
    out, head, rows = [], None, []

    def flush():
        """Emit the open block, if there is one. A heading with no rows yet is still pending -
        the blank line between a ## heading and its table must not discard the heading."""
        nonlocal head, rows
        if rows:
            out.append((head, rows))
            head, rows = None, []

    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("##"):
            flush()
            head = s.lstrip("#").strip()
            continue
        if "|" not in s:
            flush()
            continue
        if set(s) <= set("|- "):              # the rule under the header, not a row
            continue
        cells = [c.strip() for c in s.split("|")]
        if len(cells) < 3 or (rows and len(cells) != len(rows[0])):
            flush()
            continue
        rows.append(cells)
    flush()
    return out


def widths(data, floor=360):
    cols = len(data[0])
    span = [max(len(r[i]) for r in data) for i in range(cols)]
    free = GRID_TOTAL - floor * cols
    tot = sum(span) or 1
    w = [floor + int(free * s / tot) for s in span]
    w[-1] += GRID_TOTAL - sum(w)
    return w


def set_grid(tbl, w):
    grid = tbl.tblGrid
    for gc in list(grid):
        grid.remove(gc)
    for x in w:
        gc = grid.makeelement(qn("w:gridCol"), {})
        gc.set(qn("w:w"), str(x))
        grid.append(gc)


def build(doc, model, data, pt):
    """A table carrying the model's tblPr, with a bold shaded header row that repeats.

    The cells are reached through the tr/tc elements rather than through ``Table.cell``, which
    rebuilds the whole cell grid on every call: at 288 rows by 12 columns that is quadratic and
    takes minutes.
    """
    rows, cols = len(data), len(data[0])
    t = doc.add_table(rows=rows, cols=cols)
    t._tbl.remove(t._tbl.tblPr)
    t._tbl.insert(0, copy.deepcopy(model._tbl.tblPr))
    w = widths(data)
    set_grid(t._tbl, w)

    trs = t._tbl.tr_lst
    trPr = trs[0].get_or_add_trPr()
    trPr.append(trPr.makeelement(qn("w:tblHeader"), {}))

    for i, row in enumerate(data):
        tcs = trs[i].tc_lst
        for j, text in enumerate(row):
            cell = _Cell(tcs[j], t)
            tcPr = cell._tc.get_or_add_tcPr()
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = tcPr.makeelement(qn("w:tcW"), {})
                tcPr.insert(0, tcW)
            tcW.set(qn("w:w"), str(w[j]))
            tcW.set(qn("w:type"), "dxa")
            if i == 0:
                bd = tcPr.makeelement(qn("w:tcBorders"), {})
                bot = bd.makeelement(qn("w:bottom"), {})
                for k, v in (("w:val", "single"), ("w:sz", "6"), ("w:space", "0"),
                             ("w:color", "000000")):
                    bot.set(qn(k), v)
                bd.append(bot)
                tcPr.append(bd)
                shd = tcPr.makeelement(qn("w:shd"), {})
                for k, v in (("w:val", "clear"), ("w:color", "auto"), ("w:fill", "F2F2F2")):
                    shd.set(qn(k), v)
                tcPr.append(shd)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(text)
            run.font.size = Pt(pt)
            run.font.bold = True if i == 0 else None
    return t


def blank_like(anchor, el):
    """An empty paragraph carrying the anchor's own formatting, inserted after el."""
    new = copy.deepcopy(anchor._p)
    p = Paragraph(new, anchor._parent)
    for r in p.runs:
        r.text = ""
    el.addnext(new)
    return new


def main() -> int:
    DOC = find_manuscript()
    d = docx.Document(str(DOC))
    model = d.tables[-1]
    assert len(model.rows) == 64 and len(model.columns) == 4, "the model is not Supplementary Table 1"

    intro = next(p for p in d.paragraphs if INTRO_OLD in "".join(r.text for r in p.runs))
    intro.runs[0].text = INTRO_NEW
    for r in intro.runs[1:]:
        r.text = ""
    print("  intro rewritten")

    prov = list(csv.reader((FROZEN / "provenance.csv").open(encoding="utf-8", newline="")))
    cross = list(csv.reader((FROZEN / "crosswalk.csv").open(encoding="utf-8", newline="")))
    panels = md_tables(FROZEN / "supp_operating_points.md")
    assert len(prov) == 200 and len(prov[0]) == 12, f"provenance is {len(prov)}x{len(prov[0])}"
    assert len(cross) == 288 and len(cross[0]) == 12, f"crosswalk is {len(cross)}x{len(cross[0])}"
    assert len(panels) == 3, f"expected three panels in the markdown, got {len(panels)}"

    jobs = [("outputs/frozen/provenance.csv", [(None, prov, 7.0)]),
            ("outputs/frozen/supp_operating_points.md",
             [(h, r, 8.0 if len(r[0]) > 6 else 9.5) for h, r in panels]),
            ("outputs/frozen/crosswalk.csv", [(None, cross, 7.0)])]

    built = []
    for filename, tables in jobs:
        anchor = next(p for p in d.paragraphs
                      if p.text.strip() == f"Provided as: {filename}")
        anchor.runs[0].text = f"Also provided as: {filename}"
        for r in anchor.runs[1:]:
            r.text = ""
        el = anchor._p
        for head, data, pt in tables:
            el = blank_like(anchor, el)
            if head:
                cap = copy.deepcopy(anchor._p)
                cp = Paragraph(cap, anchor._parent)
                cp.runs[0].text = head
                cp.runs[0].bold = True
                for r in cp.runs[1:]:
                    r.text = ""
                el.addnext(cap)
                el = cap
            t = build(d, model, data, pt)
            el.addnext(t._tbl)
            el = t._tbl
            built.append((filename, head, t, data))
        blank_like(anchor, el)
        print(f"  {filename}: {len(tables)} table(s) placed")

    cells = 0
    for filename, head, t, data in built:
        trs = t._tbl.tr_lst
        assert len(trs) == len(data), f"{filename}: {len(trs)} rows, want {len(data)}"
        for i, row in enumerate(data):
            got = [_Cell(tc, t).text.strip() for tc in trs[i].tc_lst]
            assert got == row, f"{filename} row {i}: {got} != {row}"
            cells += len(got)
    print(f"  {cells} cells verified against their artefacts")

    d.save(str(DOC))
    print(f"-> {DOC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
