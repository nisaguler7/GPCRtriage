"""
data/report_bundle.py — the small part of the feature store the evidence report needs.

    python -m data.report_bundle        # writes outputs/report_bundle.npz from the feature store

The feature store holds every representation of every receptor and is far too large to distribute.
The report layer needs much less than that: the representations of the labelled receptors (so the
homology agent can find the nearest one), the representations of the orphan receptors it is asked
about, and the identifiers and labels the agents quote. For the selected representation that is
260 x 3840 numbers, a few megabytes, which travels with the application.

The bundle keeps the original receptor indexing, so `label_idx` and everything derived from it means
the same here as in the feature store, and an agent reading either sees the same receptor. It is
written from the feature store and is therefore a copy, never a second source: if the two disagree,
the feature store is right and the bundle is stale.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_DIR

BUNDLE = OUTPUT_DIR / "report_bundle.npz"


def export() -> Path:
    # The feature store serves whichever representation AGENTGPCR_REPR names and falls back to the
    # whole sequence when it is unset. A bundle written from the wrong representation would make the
    # homology agent search a different space from the one the predictions came from, so the trained
    # representation, recorded beside the predictions, is restored before the store is opened.
    rj = OUTPUT_DIR / "representation.json"
    if not rj.exists():
        raise SystemExit(f"{rj} is missing, so the trained representation is unknown. "
                         f"Run predict_orphans.py first.")
    trained = json.loads(rj.read_text())["repr"]
    os.environ["AGENTGPCR_REPR"] = trained

    from data.feature_engineering import load_feature_store
    st = load_feature_store()
    if st["repr"] != trained:
        raise SystemExit(f"The feature store served '{st['repr']}' where '{trained}' was asked for; "
                         f"no bundle written.")
    np.savez_compressed(
        BUNDLE,
        repr=np.array(st["repr"]),
        esm_model=np.array(str(st["esm_model"])),
        no_embs=st["no_embs"].astype(np.float32),
        o_embs=st["o_embs"].astype(np.float32),
        label_idx=st["label_idx"],
        Y=st["Y"],
        S_expr=st["S_expr"] if st.get("S_expr") is not None else np.zeros(0),
        meta=np.array(json.dumps({"names": st["names"], "uniprot": st["uniprot"],
                                  "genes": st["genes"], "no_names": st["no_names"]})),
    )
    mb = BUNDLE.stat().st_size / 1e6
    print(f"{BUNDLE}  {mb:.1f} MB  representation '{st['repr']}'  "
          f"{len(st['no_names'])} labelled + {len(st['o_embs'])} orphan receptors")
    return BUNDLE


def load_bundle() -> dict:
    """-> a store with the keys the agents read. Raises FileNotFoundError when it was never written."""
    if not BUNDLE.exists():
        raise FileNotFoundError(BUNDLE)
    z = np.load(BUNDLE, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    s_expr = z["S_expr"]
    return {"repr": str(z["repr"]), "esm_model": str(z["esm_model"]),
            "no_embs": z["no_embs"], "o_embs": z["o_embs"],
            "label_idx": z["label_idx"], "Y": z["Y"],
            "S_expr": s_expr if s_expr.size else None,
            "names": meta["names"], "uniprot": meta["uniprot"], "genes": meta["genes"],
            "no_names": meta["no_names"], "from_bundle": True}


if __name__ == "__main__":
    export()
