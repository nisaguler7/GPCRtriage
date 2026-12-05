"""
tests/test_crosswalk.py - the cohort table and the pipeline may not disagree about who is where.

    python -m tests.test_crosswalk

Like tests/test_exclusions.py and tests/test_frozen_counts.py this runs against the REAL artefacts.
It exists because the counts the manuscript quotes (184 labelled, 75 predicted, 30 orphans with a
curated coupling) are derived in three different places - the importer, the prediction run and the
crosswalk - and nothing checked that they agreed. One of them was wrong: the curated held-out set
was built by rebuilding an entry name from the workbook's UniProt mnemonic, which silently dropped
13 orphans whose GPCRdb name differs, and the set was reported as 17 where it should be 30.

Four assertions:
  1. the crosswalk's `labelled` rows are exactly the receptors in the training label file
  2. the crosswalk's `prediction` rows are exactly the receptors in the frozen prediction file
  3. assignment_reason is drawn from the closed vocabulary and is never blank
  4. the pseudogene appears, with its reason, and in no other cohort

Skips (rather than fails) whatever has not been produced yet.
"""
import csv
import os
import sys
from pathlib import Path

os.environ["AGENTGPCR_QUIET"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import OUTPUT_DIR, PSEUDOGENES

FROZEN = OUTPUT_DIR / "frozen"
CROSSWALK = FROZEN / "crosswalk.csv"
PREDICTIONS = FROZEN / "predictions.csv"
LABELS = Path(__file__).parent.parent / "data" / "verified_coupling_labels.csv"
REASONS = {"labelled", "prediction_orphan", "prediction_no_primary",
           "excluded_file_orphan_only", "excluded_pseudogene"}

missing = [p for p in (CROSSWALK, PREDICTIONS, LABELS) if not p.exists()]
if missing:
    raise SystemExit(f"[skip] {', '.join(p.name for p in missing)} not written yet "
                     "(run `python cohort_crosswalk.py`)")

rows = list(csv.DictReader(CROSSWALK.open(encoding="utf-8")))
checked = []

# 1 + 2. the cohorts, receptor for receptor rather than by count: two sets can have the same size
#        and different members, and that is exactly the error this file was written for
cw_lab = {r["uniprot"] for r in rows if r["cohort"] == "labelled"}
lab = {r["uniprot_id"] for r in csv.DictReader(LABELS.open(encoding="utf-8"))}
assert cw_lab == lab, (f"labelled cohort differs from the training labels: "
                       f"{len(cw_lab - lab)} only in the crosswalk, {len(lab - cw_lab)} only in "
                       f"the label file, e.g. {sorted(cw_lab ^ lab)[:5]}")
checked.append(f"{len(lab)} labelled receptors agree with the training labels")

cw_pred = {r["uniprot"] for r in rows if r["cohort"] == "prediction"}
pred = {r["uniprot_id"] for r in csv.DictReader(PREDICTIONS.open(encoding="utf-8"))}
assert cw_pred == pred, (f"prediction cohort differs from the frozen predictions: "
                         f"{len(cw_pred - pred)} only in the crosswalk, {len(pred - cw_pred)} only "
                         f"in the prediction file, e.g. {sorted(cw_pred ^ pred)[:5]}")
checked.append(f"{len(pred)} predicted orphans agree with the frozen prediction file")

# 3. a closed vocabulary, so a new edge case cannot be absorbed into free text
bad = {r["assignment_reason"] for r in rows} - REASONS
assert not bad, f"assignment_reason outside the closed vocabulary: {bad}"
assert all(r["assignment_reason"] for r in rows), "a row has no assignment_reason"
checked.append(f"{len(rows)} rows, every reason from the closed vocabulary")

# 4. the pseudogene, as in tests/test_exclusions.py: present, excluded, and reasoned
for name in PSEUDOGENES:
    hit = [r for r in rows if r["entry_name"] == name]
    assert len(hit) == 1, f"{name}: {len(hit)} rows in the crosswalk, expected exactly 1"
    assert hit[0]["cohort"] == "excluded", f"{name} is in cohort {hit[0]['cohort']!r}"
    assert hit[0]["assignment_reason"] == "excluded_pseudogene", hit[0]["assignment_reason"]
checked.append(f"{', '.join(PWS for PWS in PSEUDOGENES)} present and excluded with a reason")

# the number the manuscript now quotes for the curated held-out set
annotated = sum(1 for r in rows if r["cohort"] == "prediction" and r["workbook_primary"])
assert annotated == 30, (f"{annotated} orphans carry a workbook primary coupling; the manuscript "
                         "says 30. If this moved, the curated validation moved with it.")
checked.append("30 orphans in the prediction set carry a curated primary coupling")

print("crosswalk OK:", "; ".join(checked))
