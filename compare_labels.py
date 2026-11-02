"""
compare_labels.py — compare two versions of the verified coupling labels.

    python compare_labels.py data/verified_coupling_labels.before_api.csv data/verified_coupling_labels.csv

The labels the models were trained on come from the GproteinDb spreadsheet export; fetching them again
from the GtoPdb web service is an independent route to the same annotation, so a disagreement is a
finding about the data, not a bug to paper over. This script reports what differs and changes nothing:

  * receptors present in one file only
  * receptors whose primary or secondary coupling differs
  * the per-family counts of both files

If the two agree, the labels are cross-validated and nothing has to be re-run. If they differ, the
models were trained on the first file: either keep it and report the disagreement, or adopt the second
and re-run the whole pipeline. Do not mix the two.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import GPROTEIN_CLASSES

KEY = "uniprot_id"
FIELDS = ("primary", "secondary")


def load(p: str) -> pd.DataFrame:
    d = pd.read_csv(p, dtype=str).fillna("")
    if KEY not in d.columns:
        raise SystemExit(f"{p}: no '{KEY}' column (found {list(d.columns)[:8]})")
    return d.set_index(KEY)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a_path, b_path = sys.argv[1], sys.argv[2]
    a, b = load(a_path), load(b_path)
    print(f"A  {a_path}: {len(a)} receptors")
    print(f"B  {b_path}: {len(b)} receptors\n")

    only_a, only_b = sorted(set(a.index) - set(b.index)), sorted(set(b.index) - set(a.index))
    print(f"only in A ({len(only_a)}): {', '.join(only_a[:20])}{' ...' if len(only_a) > 20 else ''}")
    print(f"only in B ({len(only_b)}): {', '.join(only_b[:20])}{' ...' if len(only_b) > 20 else ''}\n")

    both = sorted(set(a.index) & set(b.index))
    fields = [f for f in FIELDS if f in a.columns and f in b.columns]
    if not fields:
        raise SystemExit(f"neither file has a {FIELDS} column; columns are {list(a.columns)}")
    rows = []
    for acc in both:
        for f in fields:
            x, y = str(a.loc[acc, f]).strip(), str(b.loc[acc, f]).strip()
            if set(filter(None, x.split("|"))) != set(filter(None, y.split("|"))):
                rows.append({"uniprot_id": acc, "field": f, "A": x or "(none)", "B": y or "(none)"})
    print(f"shared receptors: {len(both)};  differing annotations: {len(rows)}")
    if rows:
        d = pd.DataFrame(rows)
        print(d.head(40).to_string(index=False))
        if len(d) > 40:
            print(f"... and {len(d) - 40} more")
        d.to_csv("outputs/label_differences.csv", index=False)
        print("\n-> outputs/label_differences.csv")

    print("\nprimary-coupling counts")
    print(f"{'family':<9}{'A':>6}{'B':>6}")
    for c in GPROTEIN_CLASSES:
        ca = int(a["primary"].str.contains(c, regex=False).sum()) if "primary" in a else 0
        cb = int(b["primary"].str.contains(c, regex=False).sum()) if "primary" in b else 0
        print(f"{c:<9}{ca:>6}{cb:>6}")
    if not rows and not only_a and not only_b:
        print("\nThe two routes agree completely: the labels are cross-validated and nothing has to be re-run.")
    else:
        print("\nThe two routes disagree. The models were trained on A; adopting B means re-running the "
              "pipeline from data.feature_engineering onwards. Report the disagreement either way.")


if __name__ == "__main__":
    main()
