"""tests/test_regions.py - region masks + representation selection (no ESM weights, no network)."""
import os, sys, tempfile
from pathlib import Path
os.environ["AGENTGPCR_WORKDIR"] = tempfile.mkdtemp(prefix="agentgpcr_reg_")
os.environ["AGENTGPCR_QUIET"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent))
import h5py, numpy as np
from data.regions import region_masks, END_K

seg = (["N-term"] * 5 + ["TM1"] * 20 + ["ICL1"] * 6 + ["TM2"] * 20 + ["ECL1"] * 8 + ["TM3"] * 25 + ["ICL2"] * 10 +
       ["TM4"] * 20 + ["ECL2"] * 12 + ["TM5"] * 24 + ["ICL3"] * 30 + ["TM6"] * 26 + ["ECL3"] * 6 + ["TM7"] * 22 +
       ["H8"] * 8 + ["C-term"] * 15)
m = region_masks(seg)
s = np.array(seg, dtype=object)
assert m["ICL2"].sum() == 10 and m["ICL3"].sum() == 30 and m["H8C"].sum() == 23
# TM5 runs outside->inside: intracellular end = LAST residues, adjacent to ICL3
i5 = np.flatnonzero(s == "TM5"); assert m["TM5in"].sum() == END_K and m["TM5in"][i5[-1]] and not m["TM5in"][i5[0]]
# TM6 runs inside->outside: intracellular end = FIRST residues, adjacent to ICL3
i6 = np.flatnonzero(s == "TM6"); assert m["TM6in"].sum() == END_K and m["TM6in"][i6[0]] and not m["TM6in"][i6[-1]]
assert not (m["IC_union"] & m["EC_union"]).any()
assert m["IC_union"].sum() == 6 + 10 + 30 + 23 + 7 * END_K
assert m["EC_union"].sum() == 5 + 8 + 12 + 6
# an absent segment gives an empty mask, never an error
assert region_masks(["N-term", "TM1"])["ICL2"].sum() == 0
print("regions OK")

# ACTIVATION_CORE (Gentile et al. 2026) is matched on the GPCRdb x number, NOT on the Ballesteros-
# Weinstein part before it: GPCRdb returns e.g. '5.39x40' for ADRB2, so the two disagree wherever a
# helix carries a bulge, and matching the BW part would select a neighbouring residue.
gen = [""] * len(seg)
t3, t6 = np.flatnonzero(s == "TM3"), np.flatnonzero(s == "TM6")
gen[t3[5]] = "3.52x50"       # bulge: BW says 3.52, x says 50 -> this IS 3x50
gen[t3[6]] = "3.50x48"       # BW says 3.50 but x says 48 -> this is NOT 3x50
gen[t6[3]] = "6.44x44"       # both agree
mg = region_masks(seg, gen)
ac = mg["ACTIVATION_CORE"]
assert ac.sum() == 2, ac.sum()
assert ac[t3[5]] and not ac[t3[6]], "ACTIVATION_CORE must match the x number, not the BW part"
assert ac[t6[3]]
# no generic numbers at all -> empty mask, never an error
assert region_masks(seg)["ACTIVATION_CORE"].sum() == 0
print("activation core OK")

# representation selection incl. NaN fallback to the whole-sequence vector
from data.feature_engineering import _select_representation
path = Path(os.environ["AGENTGPCR_WORKDIR"]) / "t.h5"
whole = np.random.default_rng(0).normal(size=(5, 4)).astype(np.float32)
ic = whole + 10; ic[2] = np.nan
with h5py.File(path, "w") as f:
    f.create_group("regions").create_dataset("IC_union", data=ic)
with h5py.File(path, "r") as f:
    a = _select_representation(whole, f, "IC_union")
    b = _select_representation(whole, f, "whole+IC_union")
    assert np.allclose(a[2], whole[2]) and np.allclose(a[0], ic[0]) and b.shape == (5, 8)
    try:
        _select_representation(whole, f, "ICL9"); raise AssertionError("should raise")
    except RuntimeError:
        pass
print("representation OK")
