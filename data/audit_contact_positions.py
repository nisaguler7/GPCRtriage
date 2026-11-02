"""
data/audit_contact_positions.py
Checks that the published contact positions (data/g_protein_contact_positions.csv) are found in the GPCRdb
numbering fetched by data.fetch_gpcrdb_residues:  python -m data.audit_contact_positions
Prints, per selected position, in how many receptors it was resolved (should be close to the 'n_receptors' of the
source table scaled to our receptor set) and the number of CONTACT residues per receptor.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR
from data.regions import (region_masks, contact_positions, _position_label, _x_number,
                          activation_core_nodes, ACTIVATION_CORE_POSITIONS)


def main():
    ann = json.loads((DATA_DIR / "gpcrdb_residues.json").read_text())
    if not any("generic" in a for a in ann.values()):
        raise SystemExit("gpcrdb_residues.json has no generic numbers: run `python -m data.fetch_gpcrdb_residues` again.")
    want = contact_positions()
    seen, nres = Counter(), []
    for a in ann.values():
        labels = {_position_label(s, g) for s, g in zip(a["segments"], a["generic"])}
        for p in want:
            if p in labels or (p == "ICL3" and "ICL3" in a["segments"]):
                seen[p] += 1
        nres.append(int(region_masks(a["segments"], a["generic"])["CONTACT"].sum()))
    n = len(ann)
    print(f"{n} receptors; CONTACT residues per receptor: median {int(np.median(nres))}, min {min(nres)}, max {max(nres)}")
    print(f"selected positions found in at least one receptor: {len(seen)}/{len(want)}")
    miss = sorted(want - set(seen))
    print("not found anywhere:", miss if miss else "none")
    ex = next(iter(ann.values()))
    ic = [(s, g) for s, g in zip(ex["segments"], ex["generic"]) if s in ("ICL2", "ICL3")][:8]
    print("example loop residues (segment, generic number):", ic)

    # ACTIVATION_CORE: resolved per receptor, and how much it overlaps CONTACT. The two position sets
    # answer different questions, so a small overlap is the expected result, not a problem - it is why
    # both are separate candidates in models/region_ablation.py.
    want_core = activation_core_nodes()
    core_seen, core_n, both_n = Counter(), [], []
    for a in ann.values():
        m = region_masks(a["segments"], a["generic"])
        core, cont = m["ACTIVATION_CORE"], m["CONTACT"]
        core_n.append(int(core.sum()))
        both_n.append(int((core & cont).sum()))
        have = {(s, _x_number(g or "")) for s, g in zip(a["segments"], a["generic"])}
        for p in want_core & have:
            core_seen[f"{p[0][2]}x{p[1]}"] += 1
    print(f"\nACTIVATION_CORE (Gentile et al. 2026, matched on the GPCRdb x number)")
    print(f"  residues per receptor: median {int(np.median(core_n))}, min {min(core_n)}, "
          f"max {max(core_n)} (of {len(ACTIVATION_CORE_POSITIONS)} nodes)")
    short = [p for p in ACTIVATION_CORE_POSITIONS if core_seen[p] < n]
    print(f"  nodes resolved in all {n} receptors: {len(ACTIVATION_CORE_POSITIONS) - len(short)}"
          f"/{len(ACTIVATION_CORE_POSITIONS)}")
    for p in short:
        print(f"    {p}: resolved in {core_seen[p]}/{n}")
    print(f"  overlap with CONTACT: median {int(np.median(both_n))} residue(s) per receptor "
          f"-> the two sets are largely non-redundant")


if __name__ == "__main__":
    main()
