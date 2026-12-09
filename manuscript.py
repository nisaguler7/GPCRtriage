"""Where the manuscript is, resolved rather than hard-coded.

Six scripts used to carry the author's own desktop path as a literal. On the machine the paper was
written on that works; anywhere else - a reviewer's checkout of the deposit, a co-author's laptop,
a CI runner - every one of them fails on a path that cannot exist there. The availability statement
offers verify_manuscript.py as a check a reader can run, so that script in particular has to work
from a fresh clone.

The manuscript is not in the repository and should not be: it is an unpublished Word document, and
the repository is the code and the artefacts. So it is looked up instead, in this order:

  1. an explicit path, from --docx or from the caller
  2. $GPCRTRIAGE_DOCX
  3. manuscript.txt at the repository root, one line holding the path (gitignored; this is the
     convenient place to record it once on a working machine)
  4. a .docx beside or above the repository, matching MANUSCRIPT_GLOB and not a Word lock file

If none of those finds it, the error says all four rather than only the last, because a reader who
has just unzipped the deposit needs to be told where to put the file, not that a path is missing.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).parent
POINTER = ROOT / "manuscript.txt"
ENV_VAR = "GPCRTRIAGE_DOCX"
MANUSCRIPT_GLOB = "GPCRtriage*.docx"


def _candidates():
    """Beside the repository, then inside it, then one level up. Word's own ~$ lock files share
    the glob and are not documents, so they are filtered out."""
    for folder in (ROOT.parent, ROOT, ROOT.parent.parent):
        for p in sorted(folder.glob(MANUSCRIPT_GLOB)):
            if not p.name.startswith("~$") and "response" not in p.name.lower():
                yield p


def find_manuscript(explicit: str | Path | None = None, *, must_exist: bool = True) -> Path:
    """-> the manuscript's path. Raises SystemExit with instructions if it cannot be found."""
    if explicit:
        p = Path(explicit).expanduser()
        if p.exists() or not must_exist:
            return p
        raise SystemExit(f"{p} not found")

    env = os.environ.get(ENV_VAR)
    if env:
        p = Path(env).expanduser()
        if p.exists():
            return p
        raise SystemExit(f"${ENV_VAR} points at {p}, which does not exist")

    if POINTER.exists():
        line = POINTER.read_text(encoding="utf-8").strip()
        if line:
            p = Path(line).expanduser()
            if p.exists():
                return p
            raise SystemExit(f"{POINTER.name} points at {p}, which does not exist")

    found = list(_candidates())
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        names = "\n  ".join(str(p) for p in found)
        raise SystemExit(
            f"several documents match {MANUSCRIPT_GLOB}; say which one with --docx:\n  {names}")

    raise SystemExit(
        "the manuscript was not found. It is not part of this repository - it is an unpublished\n"
        "Word document - so point one of these at it:\n"
        f"  --docx \"path/to/manuscript.docx\"\n"
        f"  set {ENV_VAR} to its path\n"
        f"  write its path into {POINTER}\n"
        f"  or put it beside this folder, named to match {MANUSCRIPT_GLOB}\n"
        "\n"
        "Everything else this repository checks - the frozen artefacts against each other, and\n"
        "Table 1 against the frozen predictions - runs without it:\n"
        "  python freeze_counts.py --check\n"
        "  python tests/test_frozen_counts.py")
