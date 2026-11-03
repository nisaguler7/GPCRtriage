"""
data/regions.py
Receptor regions derived from GPCRdb protein segments (N-term, TM1, ICL1, TM2, ECL1, TM3, ICL2, TM4, ECL2,
TM5, ICL3, TM6, ECL3, TM7, H8, C-term). The G protein binds the INTRACELLULAR face of the receptor, so the
regions below are the intracellular loops, the intracellular ends of the transmembrane helices and the
C-terminal tail. The ends are taken from the helix topology (N-term outside):
    TM1, TM3, TM5, TM7 run outside -> inside : intracellular end = LAST residues
    TM2, TM4, TM6      run inside -> outside : intracellular end = FIRST residues
END_K residues are used for every helix end.
EC_union (N-term + ECL1-3) is a negative control: if it predicts coupling as well as the intracellular
regions, the signal is not specific to the G protein interface.

Two position sets come from published structural work rather than from the topology above:
  CONTACT         - positions that contact the G protein in experimental structures (Matic et al. 2023)
  ACTIVATION_CORE - the ten class A nodes that persist across OFF -> ON (Gentile et al. 2026)
They answer different questions (who touches the G protein vs. what activation needs) and are
numbered differently; see the comment on ACTIVATION_CORE_POSITIONS.
"""
from __future__ import annotations
import numpy as np

END_K = 8
LAST_ENDS = ("TM1", "TM3", "TM5", "TM7")      # intracellular end = last END_K residues
FIRST_ENDS = ("TM2", "TM4", "TM6")            # intracellular end = first END_K residues
REGION_NAMES = ["ICL1", "ICL2", "ICL3", "TM3in", "TM5in", "TM6in", "H8C", "IC_union", "EC_union",
                "CONTACT", "ACTIVATION_CORE", "CONTACT_NUMBERED", "CONTACT_REST"]

# Class A activation core: the ten network nodes that survive the OFF -> ON transition. Gentile S,
# Felline A, Mazzali S, Fanelli F. "Landscape of G Protein-Coupled Receptor Function from Structure
# Networks." JACS Au 2026;6(8):4718-4739, doi:10.1021/jacsau.6c00851 (1,728 PDB structures). Class A
# shares 0 % of its state-specific contacts between OFF and ON, yet these ten nodes persist; 3x49/3x50
# are the E/DRY motif, and G protein binding narrows the communication paths onto 3x50.
#
# Written in GPCRdb STRUCTURE-BASED generic numbering - the part AFTER the 'x' in
# display_generic_number - which is NOT the Ballesteros-Weinstein part before it. GPCRdb returns e.g.
# '5.39x40' and '7.44x43' for ADRB2, so the two disagree wherever a helix carries a bulge; matching the
# BW part would silently select a neighbouring residue. _x_number() is used for that reason, and this
# is the one difference from CONTACT, whose source table (Matic et al. 2023) is in BW numbering.
ACTIVATION_CORE_POSITIONS = ("1x53", "2x43", "3x40", "3x49", "3x50",
                             "5x58", "6x44", "6x48", "7x45", "7x53")


def contact_positions() -> set:
    """Positions contacting the G protein in experimental structures (data/g_protein_contact_positions.csv,
    Matic et al. 2023, see the README next to it): e.g. {'3.53', '6.36', 'ICL2.51', 'ICL3'}."""
    import pandas as pd
    from config import DATA_DIR
    p = DATA_DIR / "g_protein_contact_positions.csv"
    if not p.exists():
        return set()
    d = pd.read_csv(p)
    return set(d.loc[d["selected"].astype(bool), "pos"].astype(str))


def _x_number(generic: str) -> str:
    """GPCRdb display_generic_number -> its structure-based generic number ('5.39x40' -> '40').
    Empty when the residue carries no generic number (loops outside the numbered stretches)."""
    import re
    m = re.search(r"x(\d+)$", generic or "")
    return m.group(1) if m else ""


def activation_core_nodes() -> set:
    """{(segment, x-number)} of ACTIVATION_CORE_POSITIONS, e.g. {('TM3', '50'), ...}."""
    return {(f"TM{p[0]}", p.split("x")[1]) for p in ACTIVATION_CORE_POSITIONS}


def _position_label(segment: str, generic: str) -> str:
    """GPCRdb display_generic_number (e.g. '3.53x53', '34.51x51', '8.47x47') -> label used in the contact table
    ('3.53', 'ICL2.51', '8.47'). Loop positions are labelled by segment and the number after 'x'."""
    import re
    if not generic:
        return ""
    if segment in ("ICL1", "ICL2"):
        m = re.search(r"x(\d+)$", generic) or re.search(r"\.(\d+)$", generic)
        return f"{segment}.{m.group(1)}" if m else ""
    return generic.split("x")[0]


def region_masks(segments: list, generic: list | None = None) -> dict[str, np.ndarray]:
    seg = np.array([s if s else "" for s in segments], dtype=object)
    n = len(seg)

    def whole(*names):
        return np.isin(seg, names)

    def end(name, last):
        m = np.zeros(n, bool)
        idx = np.flatnonzero(seg == name)
        if len(idx):
            m[idx[-END_K:] if last else idx[:END_K]] = True
        return m

    m = {"ICL1": whole("ICL1"), "ICL2": whole("ICL2"), "ICL3": whole("ICL3"),
         "TM3in": end("TM3", True), "TM5in": end("TM5", True), "TM6in": end("TM6", False),
         "H8C": whole("H8", "C-term")}
    ic = whole("ICL1", "ICL2", "ICL3", "H8", "C-term")
    for t in LAST_ENDS:
        ic = ic | end(t, True)
    for t in FIRST_ENDS:
        ic = ic | end(t, False)
    m["IC_union"] = ic
    m["EC_union"] = whole("N-term", "ECL1", "ECL2", "ECL3")
    contact = np.zeros(n, bool)
    core = np.zeros(n, bool)
    if generic is not None and len(generic) == n:
        want = contact_positions()
        want_core = activation_core_nodes()
        for i, (sg, g) in enumerate(zip(seg, generic)):
            # The source table lists "ICL3" as a whole segment rather than a numbered position, so
            # the clause below marks EVERY ICL3 residue. CONTACT is therefore 29-51 residues without
            # ICL3 and up to 261 with it, its size correlating with ICL3 length at r = 0.995, and 45
            # of 258 receptors exceed 80 residues. Describe CONTACT as "the contact positions plus
            # the whole of ICL3"; "the 52 contact positions" is not what it is.
            #
            # It looked like the reason CONTACT underperforms. It is not. CONTACT_NUMBERED below
            # drops the clause, and in a fresh ESM pass it scores 0.538 against CONTACT's 0.560,
            # with a family-level paired interval that includes zero either way. The loop is real
            # and the explanation was wrong; see PAPER_NUMBERS statement 8.
            #
            # The rule stays as it is regardless: the feature store, the ablation and the selected
            # representation were all computed with it.
            contact[i] = (_position_label(sg, g or "") in want) or (sg == "ICL3" and "ICL3" in want)
            core[i] = (sg, _x_number(g or "")) in want_core
    m["CONTACT"] = contact
    m["ACTIVATION_CORE"] = core
    # CONTACT without the whole-segment ICL3 clause: only positions the table names by number, a
    # 29-51 residue interface signature that does not grow with the length of a disordered loop.
    # CONTACT_REST is the part of it the selected representation does not already read.
    #
    # Both were measured and neither is used. Added to the selected representation: CONTACT_NUMBERED
    # -0.009 [-0.068, +0.044], CONTACT_REST -0.018 [-0.069, +0.032]; CONTACT_REST on its own is
    # worse than the selection, -0.158 [-0.272, -0.059]. They are kept so the test is on the record
    # and nobody derives the idea again. One thing they are good at: CONTACT_NUMBERED alone reaches
    # G12/13 AUROC 0.728, the best of any single 1280-d block (whole-sequence 0.537) - the interface
    # positions do carry G12/13 signal, they just do not add to what the selection already reads.
    # The feature store predates them, so AGENTGPCR_REPR cannot use them without a rebuild.
    numbered = contact & ~((seg == "ICL3") & ~_named_icl3(seg, generic, n))
    m["CONTACT_NUMBERED"] = numbered
    m["CONTACT_REST"] = numbered & ~(m["ICL2"] | m["TM5in"] | m["TM6in"])
    return m


def _named_icl3(seg, generic, n) -> np.ndarray:
    """ICL3 residues the contact table names by their own generic number, as opposed to the ones it
    catches only through the bare 'ICL3' segment entry."""
    out = np.zeros(n, bool)
    if generic is None or len(generic) != n:
        return out
    want = contact_positions()
    for i, (sg, g) in enumerate(zip(seg, generic)):
        if sg == "ICL3":
            out[i] = _position_label(sg, g or "") in want
    return out
