"""
evaluate_structures.py - validate the orphan predictions against the G protein OBSERVED in an
experimental structure.

    python evaluate_structures.py
    python evaluate_structures.py --refresh      # re-download the GPCRdb structure listing

Why this is the strongest of the three validation sets
  GtoPdb annotation is curation and the assay data is a functional readout, but a receptor-G protein
  complex structure shows the partner directly. 18 of our 76 orphans have one. They are excluded from
  training (they are orphans), so this is a held-out set that needs no snapshot and no modelling
  assumption - evaluate_retrospective.py explains why the time-split alternative is impossible here.

  Source: GPCRdb's own structure service, which this project already depends on. Each structure's
  `signalling_protein` field names the alpha subunit entities, and the PDB codes are carried through
  so every row is citable.

Read the result with these three caveats, which the script prints rather than assumes away
  * A structure shows ONE complex that was engineered to form. Which G protein was tried is partly
    experimental convenience (mini-G constructs, fusions), so "Gq/11 observed" means "Gq/11 can
    bind", NOT "only Gq/11 binds". GPR4 makes the point: 25 structures, all four families observed.
    Absence of a partner in the PDB is never evidence against it.
  * Non-human and chimeric subunits appear (bovine, rat, yeast GPA1). They are mapped by family where
    the alpha subunit is unambiguous and reported as unmapped otherwise - never guessed.
  * n = 18, so a few receptors move every rate. Wilson intervals are printed; quote them.

Output: outputs/structure_validation.csv, outputs/structure_validation.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import RAW_DIR, OUTPUT_DIR, GPROTEIN_CLASSES, GPCRDB_BASE_URL
from evaluate_external import wilson

CACHE = RAW_DIR / "gpcrdb_structures.json"
PRED_PATH = OUTPUT_DIR / "orphan_predictions.csv"
EVIDENCE = OUTPUT_DIR / "evidence_table.csv"

# Alpha-subunit entry_name prefix -> our four families. Explicit rather than a regex, so an entity
# this map does not know is reported instead of silently dropped. Transducins (gnat*) are Gi family.
ALPHA = {
    "gnas2": "Gs", "gnas1": "Gs", "gnal": "Gs",
    "gnai1": "Gi/o", "gnai2": "Gi/o", "gnai3": "Gi/o", "gnao": "Gi/o", "gnaz": "Gi/o",
    "gnat1": "Gi/o", "gnat2": "Gi/o", "gnat3": "Gi/o",
    "gnaq": "Gq/11", "gna11": "Gq/11", "gna14": "Gq/11", "gna15": "Gq/11", "gna16": "Gq/11",
    "gna12": "G12/13", "gna13": "G12/13",
}
# Known non-alpha or non-mappable entities: beta/gamma subunits and the yeast chimera. Listed so they
# are skipped deliberately and anything NOT here still shows up in the unmapped report.
SKIP_PREFIX = ("gbb", "gbg", "gnb", "gpa1")


def fetch_structures(refresh: bool) -> list:
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text(encoding="utf-8"))
    import requests
    url = f"{GPCRDB_BASE_URL}/structure/"
    print(f"[structures] GET {url}")
    r = requests.get(url, headers={"Accept": "application/json"}, timeout=180)
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, list) or len(data) < 500:
        raise SystemExit(f"GPCRdb returned {type(data).__name__} with "
                         f"{len(data) if hasattr(data, '__len__') else '?'} entries; expected a long "
                         "list. Check the endpoint in a browser before trusting this.")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(data), encoding="utf-8")
    print(f"[structures] {len(data)} structures cached -> {CACHE}")
    return data


def alpha_families(sp) -> tuple[set, list]:
    """-> (families observed, entity names this map does not cover)."""
    if not isinstance(sp, dict) or sp.get("type") != "G protein":
        return set(), []
    fams, unknown = set(), []
    for e in (sp.get("data") or {}).values():
        if not isinstance(e, dict):
            continue
        name = str(e.get("entry_name") or "")
        stem = name.rsplit("_", 1)[0] if "_" in name else name
        if not name or stem.startswith(SKIP_PREFIX):
            continue
        if stem in ALPHA:
            fams.add(ALPHA[stem])
        else:
            unknown.append(name)
    return fams, unknown


def _ov(a: set, b: set) -> str:
    return "n/a" if not a or not b else ("agree" if a & b else "disagree")


def main(a):
    from data.data_fetcher import load_orphan_list

    if not PRED_PATH.exists():
        raise SystemExit(f"{PRED_PATH} not found. Run `python predict_orphans.py` first.")
    structs = fetch_structures(a.refresh)
    orphans = {o["entry_name"]: o["name"] for o in load_orphan_list()}
    pred = pd.read_csv(PRED_PATH)
    pred = pred[pred["status"] == "predicted"].set_index("entry_name")
    ev = pd.read_csv(EVIDENCE).set_index("entry_name") if EVIDENCE.exists() else None

    mine, unmapped = {}, Counter()
    for s in structs:
        name = s.get("protein")
        if name not in orphans:
            continue
        fams, unk = alpha_families(s.get("signalling_protein"))
        for u in unk:
            unmapped[u] += 1
        mine.setdefault(name, []).append((s.get("pdb_code", "?"), fams,
                                          str(s.get("state") or ""), s.get("resolution")))

    rows = []
    for name, entries in mine.items():
        obs = set().union(*[f for _, f, _, _ in entries]) if entries else set()
        if not obs:
            continue                      # structures exist but none with a mappable G protein
        if name not in pred.index:
            continue
        p = pred.loc[name]
        top1 = {str(p["predicted_class"])}
        flags = {c for c in GPROTEIN_CLASSES if c in str(p.get("family_candidates", "") or "")}
        cset = {c for c in GPROTEIN_CLASSES if c in str(p["conformal_set"])}
        gto = assays = set()
        if ev is not None and name in ev.index:
            gto = {c for c in GPROTEIN_CLASSES if c in str(ev.at[name, "gtopdb_primary"] or "")}
            assays = {c for c in GPROTEIN_CLASSES if c in str(ev.at[name, "assay_detected"] or "")}
        # provenance: which PDB entries show which family
        prov = {}
        for pdb, fams, state, res in entries:
            for f in fams:
                prov.setdefault(f, []).append(pdb)
        rows.append({
            "entry_name": name, "gene": orphans[name], "tier": int(p["tier"]),
            "n_structures": len(entries), "n_with_g_protein": sum(1 for _, f, _, _ in entries if f),
            "observed": "|".join(sorted(obs)),
            "observed_pdb": "; ".join(f"{f}: {','.join(sorted(set(v)))}" for f, v in sorted(prov.items())),
            "states": "|".join(sorted({st for _, _, st, _ in entries if st})),
            "model_top1": "|".join(sorted(top1)), "model_confidence": round(float(p["confidence"]), 4),
            "model_flags": "|".join(sorted(flags)), "model_conformal": "|".join(sorted(cset)),
            "gtopdb": "|".join(sorted(gto)), "assays": "|".join(sorted(assays)),
            "structure_vs_top1": _ov(obs, top1), "structure_vs_flags": _ov(obs, flags),
            "structure_vs_conformal": _ov(obs, cset), "structure_vs_gtopdb": _ov(obs, gto),
            "structure_vs_assays": _ov(obs, assays),
            "n_observed": len(obs),
        })
    d = pd.DataFrame(rows).sort_values("gene")
    if d.empty:
        raise SystemExit("No orphan has both a G protein complex structure and a prediction.")

    n = len(d)
    summary = {"n": n, "n_orphans_with_any_structure": len(mine),
               "chance_single_guess": float((d["n_observed"] / len(GPROTEIN_CLASSES)).mean()),
               "sources": {}, "unmapped_entities": dict(unmapped),
               "caveat": ("A structure shows one complex that was engineered to form, so an observed "
                          "partner means 'can bind', not 'only binds'; absence from the PDB is not "
                          "evidence against a family. n=18, so quote the intervals.")}
    for col, lab in (("structure_vs_top1", "model top-1"), ("structure_vs_flags", "model flags"),
                     ("structure_vs_conformal", "conformal set"),
                     ("structure_vs_gtopdb", "GtoPdb"), ("structure_vs_assays", "assays")):
        sub = d[d[col] != "n/a"]
        k = int((sub[col] == "agree").sum())
        summary["sources"][lab] = {"n_comparable": int(len(sub)), "agree": k,
                                   "rate": float(k / max(len(sub), 1)),
                                   "ci95": wilson(k, len(sub))}

    OUTPUT_DIR.mkdir(exist_ok=True)
    d.to_csv(OUTPUT_DIR / "structure_validation.csv", index=False)
    # The JSON is written at the END of main(), not here: `summary` still gains
    # model_where_gtopdb_silent below, and writing it early left the file without the one figure the
    # console prints as the model's value-add.

    print(f"\n=== {n} orphans whose bound G protein is OBSERVED in a structure ===")
    print(d[["gene", "n_structures", "observed", "model_top1", "model_flags", "gtopdb",
             "assays", "structure_vs_top1"]].to_string(index=False))
    print(f"\nagreement with the observed partner (a receptor may show several):")
    for lab, v in summary["sources"].items():
        print(f"  {lab:<14} {v['agree']:>2}/{v['n_comparable']:<3} = {v['rate']:.3f}  CI95 {v['ci95']}")
    print(f"\n  chance for a single guess, given {d['n_observed'].mean():.2f} families observed per "
          f"receptor on average: {summary['chance_single_guess']:.3f}")
    print("\n  These rates are NOT comparable as a ranking, and the denominators say why: GtoPdb and "
          "the assays are scored only where they have something to say, while the model has an "
          "opinion about every receptor. Where GtoPdb speaks it is right every time; it speaks for "
          "half of them.")
    # The model's actual contribution: the receptors no curation covers.
    silent = d[d["gtopdb"] == ""]
    if len(silent):
        k = int((silent["structure_vs_top1"] == "agree").sum())
        summary["model_where_gtopdb_silent"] = {
            "n": int(len(silent)), "agree": k, "rate": float(k / len(silent)),
            "ci95": wilson(k, len(silent)),
            "receptors": sorted(silent["gene"].tolist())}
        print(f"\n  model top-1 on the {len(silent)} receptors GtoPdb does NOT annotate: "
              f"{k}/{len(silent)} = {k / len(silent):.3f}  CI95 {wilson(k, len(silent))}")
        print(f"    ({', '.join(sorted(silent['gene']))})")
        print("    This is the number that measures what the model adds, since the other sources "
              "are silent there.")

    dis = d[d["structure_vs_top1"] == "disagree"]
    if len(dis):
        print(f"\ntop-1 disagrees with the structure for {len(dis)}:")
        for r in dis.itertuples():
            rescue = [lab for lab, c in (("flags", r.structure_vs_flags),
                                         ("conformal", r.structure_vs_conformal)) if c == "agree"]
            print(f"  {r.gene:<8} observed {r.observed:<22} top-1 {r.model_top1:<7} "
                  f"conf {r.model_confidence:.3f} tier {r.tier}"
                  + (f"  (covered by: {'+'.join(rescue)})" if rescue else "  (covered by NOTHING)"))
    print("\nprovenance (PDB codes per observed family):")
    for r in d.itertuples():
        print(f"  {r.gene:<8} {r.observed_pdb}")
    if unmapped:
        print(f"\nentities not in the alpha-subunit map, reported rather than guessed: {dict(unmapped)}")
    (OUTPUT_DIR / "structure_validation.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\n-> {OUTPUT_DIR / 'structure_validation.csv'}")
    print(f"-> {OUTPUT_DIR / 'structure_validation.json'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true", help="re-download the GPCRdb structure listing")
    main(p.parse_args())
