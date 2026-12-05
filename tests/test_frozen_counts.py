"""
tests/test_frozen_counts.py - the paper's counts and the artefacts may not drift apart.

    python -m tests.test_frozen_counts

Like tests/test_exclusions.py this runs against the REAL artefacts, not a scratch directory: the
point is the files the manuscript quotes. It exists because Table 1 published the labelled-receptor
flag counts (59 / 63 / 55 / 38) under the name "orphans flagged", while the Results quoted the
orphan counts (37 / 20 / 15 / 19). Both sets of numbers were correct; one name covered two
quantities, and nothing checked it. Now something does.

Four assertions, each closing one way the paper and the code could disagree:
  1. every value in the regenerated Table 1 matches what the manuscript published
  2. the frozen orphan file reproduces predict_orphans.py's own flag column, receptor by receptor
  3. the two flag counts stay distinguishable - 91 on the orphans, 215 on the labelled set
  4. the excluded pseudogene is absent from both frozen files

Skips (rather than fails) whatever has not been produced yet, so it is safe to run at any time.
"""
import json
import os
import sys
from pathlib import Path

os.environ["AGENTGPCR_QUIET"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from config import GPROTEIN_CLASSES, OUTPUT_DIR, PSEUDOGENES

FROZEN = OUTPUT_DIR / "frozen"
checked = []

needed = [FROZEN / "predictions.csv", FROZEN / "labelled_oof.csv", FROZEN / "counts.json"]
missing = [p for p in needed if not p.exists()]
if missing:
    raise SystemExit(f"[skip] {', '.join(p.name for p in missing)} not written yet "
                     "(run `python freeze_counts.py`)")

orph = pd.read_csv(FROZEN / "predictions.csv")
lab = pd.read_csv(FROZEN / "labelled_oof.csv")
counts = json.loads((FROZEN / "counts.json").read_text(encoding="utf-8"))

# 1. the regenerated table against the published one. freeze_counts.PUBLISHED is the manuscript's
#    own row of values, so this is the same comparison `freeze_counts.py --check` makes - run here
#    too, because a test suite is where a build failure belongs.
import freeze_counts  # noqa: E402

bad = freeze_counts.check(counts)
assert not bad, f"{bad} regenerated value(s) disagree with the published Table 1"
checked.append("Table 1 (13 columns x 4 families) matches the published values")

# 2. the frozen flags against the pipeline's own flag column, receptor by receptor. The frozen file
#    rebuilds the scores at full precision; orphan_predictions.csv rounds them to four decimals, so
#    this is the assertion that keeps the rounding from silently moving a count. Each threshold is
#    an isotonic plateau value, and a flag exactly on its threshold is the case at risk.
pj = OUTPUT_DIR / "orphan_predictions.json"
if pj.exists():
    recs = {r["entry_name"]: r for r in json.loads(pj.read_text(encoding="utf-8"))}
    disagree = []
    for name, grp in orph.groupby("entry_name"):
        frozen = {r.family for r in grp.itertuples() if r.flagged}
        stored = {s for s in str(recs[name]["family_candidates"]).split("|") if s}
        if frozen != stored:
            disagree.append((name, sorted(frozen), sorted(stored)))
    assert not disagree, (f"{len(disagree)} orphan(s) flagged differently in the frozen file than in "
                          f"orphan_predictions.json, e.g. {disagree[:3]}")
    checked.append(f"flags agree with the pipeline for all {orph.entry_name.nunique()} orphans "
                   f"({int(orph.boundary.sum())} of them exactly on their threshold)")
else:
    print(f"[skip] {pj.name} not written yet (run python predict_orphans.py)")

# 3. the two flag counts must stay different quantities. A change that made them equal, or that
#    moved either total, is the error this file was written for.
t = counts["totals"]
assert int(orph.flagged.sum()) == t["flags_orphan_total"] == 91, (
    f"orphan flags: frozen file has {int(orph.flagged.sum())}, counts.json says "
    f"{t['flags_orphan_total']}, the paper says 91")
assert int(lab.flagged.sum()) == t["flags_labelled_total"] == 215, (
    f"labelled out-of-fold flags: frozen file has {int(lab.flagged.sum())}, counts.json says "
    f"{t['flags_labelled_total']}, Table 1's column sums to 215")
per_fam = {f: int(counts["families"][f]["n_flagged_orphan"]) for f in GPROTEIN_CLASSES}
assert per_fam == {"Gs": 37, "Gi/o": 20, "Gq/11": 15, "G12/13": 19}, per_fam
checked.append("91 orphan flags and 215 labelled out-of-fold flags, reported separately")

# 4. the pseudogene, as in tests/test_exclusions.py: no prediction may be readable for a receptor
#    that encodes no protein, and the frozen file is now one more place a prediction can be read.
flagged = set(PSEUDOGENES)
for name, d in (("predictions.csv", orph), ("labelled_oof.csv", lab)):
    hits = flagged & set(d["entry_name"].astype(str))
    assert not hits, f"{name}: {hits} present"
assert orph.entry_name.nunique() == 75 and lab.entry_name.nunique() == 184, (
    f"{orph.entry_name.nunique()} orphans and {lab.entry_name.nunique()} labelled receptors, "
    "expected 75 and 184")
checked.append("75 orphans, 184 labelled, no excluded pseudogene in either file")

print("frozen counts OK:", "; ".join(checked))
