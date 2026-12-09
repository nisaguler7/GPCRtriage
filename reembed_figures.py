"""Put the re-rendered figures back into the manuscript, in place.

verify_manuscript.py hashes every picture in word/media against outputs/figures/, so a figure that
has been redrawn but not re-inserted fails the check - which is the whole point of that check. The
pictures are matched to figure numbers by document order rather than by filename, because Word
names the media parts in the order it happens to have written them and that order means nothing.

Only the image bytes are replaced. The drawing element that holds the on-page width and height is
untouched, and every figure keeps its figsize, so nothing is rescaled.
"""
import sys
from pathlib import Path

import docx

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))
from manuscript import find_manuscript

FIGS = Path(__file__).parent / "outputs" / "figures"

STEMS = ["fig1_representation", "fig2_schematic", "fig3_calibration",
         "fig4_homology", "fig5_external", "fig6_assay_burden"]
REDRAWN = {"fig3_calibration", "fig4_homology", "fig5_external", "fig6_assay_burden"}

EMBED = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"


def main() -> int:
    doc_path = find_manuscript()
    d = docx.Document(str(doc_path))
    rids = [n.get(EMBED) for n in d.element.body.iter()
            if n.tag.endswith("}blip") and n.get(EMBED)]
    if len(rids) != len(STEMS):
        raise SystemExit(f"{len(rids)} pictures in the document, {len(STEMS)} figures expected")

    for stem, rid in zip(STEMS, rids):
        part = d.part.related_parts[rid]
        if stem not in REDRAWN:
            print(f"  Figure {STEMS.index(stem) + 1}  {stem}  left alone")
            continue
        data = (FIGS / f"{stem}.png").read_bytes()
        was = len(part.blob)
        part._blob = data
        print(f"  Figure {STEMS.index(stem) + 1}  {stem}  {was // 1024} -> "
              f"{len(data) // 1024} KB  ({part.partname})")

    d.save(str(doc_path))
    print(f"-> {doc_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
