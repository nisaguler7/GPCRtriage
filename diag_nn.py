"""Why do the pipeline and the homology agent report different similarities for the same neighbour?
Computes both for one orphan receptor and prints the intermediate quantities.
    python diag_nn.py gpr20_human
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import os
from config import OUTPUT_DIR
rj = OUTPUT_DIR / "representation.json"
if rj.exists() and not os.environ.get("AGENTGPCR_REPR"):
    os.environ["AGENTGPCR_REPR"] = json.loads(rj.read_text())["repr"]   # match the trained models
from data.feature_engineering import load_feature_store
from models.similarity import centred_cos

name = sys.argv[1] if len(sys.argv) > 1 else "gpr20_human"
st = load_feature_store()
r = st["o_names"].index(name)
gi = int(st["orphan_idx"][r])
print(f"{name}: orphan_idx={r}, global_idx={gi}, repr={st['repr']}, esm={st['esm_model']}")
print("emb[gi] equals o_embs[r]:", bool(np.array_equal(st["emb"][gi], st["o_embs"][r])))

ref = st["no_embs"]
mu, sd = ref.mean(0, keepdims=True), ref.std(0, keepdims=True) + 1e-6
def _z(a):
    z = (a - mu) / sd
    return z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-9)
sims_fusion = _z(ref) @ _z(st["emb"][gi][None, :])[0]
sims_agent = centred_cos(np.asarray(st["o_embs"][r])[None, :], ref)[0]
j1, j2 = int(sims_fusion.argmax()), int(sims_agent.argmax())
print(f"fusion : {st['no_names'][j1]}  {sims_fusion[j1]:.4f}")
print(f"agent  : {st['no_names'][j2]}  {sims_agent[j2]:.4f}")
print("max abs difference between the two vectors:", float(np.abs(sims_fusion - sims_agent).max()))

p = OUTPUT_DIR / "orphan_predictions.json"
if p.exists():
    d = {x["entry_name"]: x for x in json.loads(p.read_text())}.get(name)
    if d:
        ml = d["ml_output"]
        print(f"stored : {ml['nearest_neighbor']}  {ml['neighbor_sim']:.4f}   (outputs/orphan_predictions.json)")
        print("If 'stored' differs from 'fusion', the file predates the current feature store: "
              "re-run `python predict_orphans.py`.")
