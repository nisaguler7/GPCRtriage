"""Give Supplementary Tables 2 to 4 the same page furniture as Supplementary Table 1.

They were set under one shared "SUPPLEMENTARY TABLES 2 TO 4" heading, with an introductory
sentence and a deposit filename under each caption. Supplementary Table 1 has none of that: a
heading of its own, its caption, the table. Four tables set three different ways is a formatting
accident, so the three take Table 1's arrangement.

The deposit filenames go with the introduction. Nothing is lost by dropping them: the Methods
availability paragraph already states that every artefact is deposited and that the tables are
written from those artefacts only.

The headings are deep copies of the existing section heading, so they carry its real formatting
rather than a guess at it, and the blank-line spacing around each table is copied from the
spacing around Supplementary Table 1 rather than assumed.
"""
import copy
import sys
from pathlib import Path

import docx
from docx.text.paragraph import Paragraph

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))
from manuscript import find_manuscript

OLD_HEAD = "SUPPLEMENTARY TABLES 2 TO 4"
INTRO = ("Each of the three tables below is printed in full, and each is also deposited as a "
         "machine-readable file named under its caption. Supplementary Table 1 above is "
         "unchanged.")


def find(d, pred):
    return next(p for p in d.paragraphs if pred(p.text.strip()))


def drop(p):
    p._p.getparent().remove(p._p)


def main() -> int:
    DOC = find_manuscript()
    d = docx.Document(str(DOC))

    # ---- what Supplementary Table 1 actually looks like ---------------------------
    body = list(d.element.body.iterchildren())
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    texts = [Paragraph(ch, d).text.strip() if ch.tag == W + "p" else "<TBL>" for ch in body]
    i = texts.index("SUPPLEMENTARY TABLE 1")
    j = texts.index("<TBL>", i)
    print(f"  model: heading, {j - i - 1} paragraph(s), table, "
          f"{texts[j + 1:].index('SUPPLEMENTARY TABLES 2 TO 4')} blank(s) before the next heading")

    head_model = find(d, lambda t: t == OLD_HEAD)
    blank_model = Paragraph(copy.deepcopy(body[j - 1]), head_model._parent)   # the blank under the caption
    for r in blank_model.runs:
        r.text = ""

    # ---- the shared heading becomes Supplementary Table 2's own --------------------
    head_model.runs[0].text = "SUPPLEMENTARY TABLE 2"
    for r in head_model.runs[1:]:
        r.text = ""
    print("  heading rewritten: SUPPLEMENTARY TABLE 2")

    drop(find(d, lambda t: t == INTRO))
    print("  introductory sentence removed")

    for p in [p for p in d.paragraphs if p.text.strip().startswith("Also provided as:")]:
        print(f"  removed  {p.text.strip()}")
        drop(p)

    # ---- a heading of its own for 3 and 4 -----------------------------------------
    for n in (3, 4):
        cap = find(d, lambda t, n=n: t.startswith(f"Supplementary Table {n} |"))
        head = copy.deepcopy(head_model._p)
        hp = Paragraph(head, cap._parent)
        hp.runs[0].text = f"SUPPLEMENTARY TABLE {n}"
        for r in hp.runs[1:]:
            r.text = ""
        cap._p.addprevious(copy.deepcopy(blank_model._p))   # second blank, as under Table 1
        cap._p.addprevious(head)
        print(f"  heading added: SUPPLEMENTARY TABLE {n}")

    d.save(str(DOC))
    print(f"-> {DOC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
