"""
tests/test_exclusions.py - negative control on the REAL artefacts: a receptor that encodes no protein
must not appear anywhere a prediction could be read from.

    python -m tests.test_exclusions

Unlike the other tests this one deliberately does NOT point AGENTGPCR_WORKDIR at a scratch directory:
the whole point is to check the files the application and the paper actually use. It is the automatic
check that replaced the old behaviour of carrying GPR79 through the pipeline as a visible
"not predictable" row - that row was a free sanity check, and this file is what keeps it.

Skips (rather than fails) whatever has not been produced yet, so it is safe to run at any time.
"""
import json
import os
import sys
from pathlib import Path

os.environ["AGENTGPCR_QUIET"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from config import PSEUDOGENES, DATA_DIR, OUTPUT_DIR
from data.feature_engineering import FEATURE_STORE, EXCLUDED_PSEUDOGENES

FLAGGED = set(PSEUDOGENES)
assert FLAGGED, "config.PSEUDOGENES is empty: nothing to check, and the exclusion rule is unenforced"
checked = []

# 1. the audit trail the methods section cites
if EXCLUDED_PSEUDOGENES.exists():
    ex = pd.read_csv(EXCLUDED_PSEUDOGENES, sep="\t")
    assert set(ex["entry_name"]) == FLAGGED, f"{EXCLUDED_PSEUDOGENES.name} lists {set(ex['entry_name'])}, expected {FLAGGED}"
    assert ex["reason"].astype(str).str.strip().ne("").all(), "every excluded receptor needs a reason to cite"
    checked.append(f"audit trail ({len(ex)} row(s), all with a reason)")
else:
    print(f"[skip] {EXCLUDED_PSEUDOGENES} not written yet (run data.feature_engineering)")

# 2. the feature store: no flagged receptor, and the is_pseudogene column is all-False
if FEATURE_STORE.exists():
    import h5py
    with h5py.File(FEATURE_STORE, "r") as f:
        names = set(json.loads(f["receptors"].attrs["entry_names"]))
        isp = f["receptors/is_pseudogene"][:]
    leaked = names & FLAGGED
    assert not leaked, f"{FEATURE_STORE.name} still contains {leaked}"
    assert not isp.any(), f"{int(isp.sum())} row(s) flagged as pseudogene survived into the store"
    checked.append(f"feature store ({len(names)} receptors, none flagged)")
else:
    print(f"[skip] {FEATURE_STORE} not built yet")

# 3. the orphan list the store was built from must still name them (we exclude, we do not rewrite
#    the source list) - otherwise the exclusion would become invisible and unauditable
resolved = DATA_DIR / "orphan_list_resolved.csv"
if resolved.exists():
    res = pd.read_csv(resolved)
    still = FLAGGED & set(res["entry_name"])
    assert still == FLAGGED, (f"{resolved.name} no longer lists {FLAGGED - still}; the source list must keep "
                              "them so the exclusion stays visible and reproducible")
    checked.append(f"source orphan list still names {len(still)} excluded receptor(s)")

# 4. the artefacts a reader or the application would take a prediction from
for name in ("orphan_predictions.csv", "orphan_family_shortlist.csv", "external_validation.csv",
             "retrospective.csv", "orphan_gtopdb_validation.csv", "evidence_table.csv",
             "evidence_sources.csv"):
    p = OUTPUT_DIR / name
    if not p.exists():
        continue
    d = pd.read_csv(p)
    for col in ("entry_name", "gene"):
        if col in d.columns:
            hits = FLAGGED & set(d[col].astype(str))
            assert not hits, f"{name}: {hits} appears in column '{col}'"
    checked.append(name)

pj = OUTPUT_DIR / "orphan_predictions.json"
if pj.exists():
    js = json.loads(pj.read_text())
    hits = FLAGGED & {str(o.get("entry_name", "")) for o in js}
    assert not hits, f"orphan_predictions.json: {hits} present"
    # and nothing may be reported as unpredictable any more: the reason is now exclusion, not a flag
    npr = [o["entry_name"] for o in js if o.get("status") == "not_predictable"]
    assert not npr, (f"{len(npr)} receptor(s) still reported 'not_predictable' ({npr[:5]}); flagged receptors "
                     "are excluded upstream now, so this status should no longer occur on real data")
    checked.append(f"orphan_predictions.json ({len(js)} orphans, none unpredictable)")

if not checked:
    raise SystemExit("nothing to check yet: build the feature store first (python -m data.feature_engineering)")
print("exclusions OK:", "; ".join(checked))
