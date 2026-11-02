"""
tests/e2e_synthetic.py - runs train.py --quick and the app's loading/fusion path on a SYNTHETIC feature store
(no network, no ESM weights). Proves wiring: MAML trained in train.py and used for orphans, homology
features at train+inference, conformal calibrated, expression axis, pseudogene handling, fusion weights.
    python -m tests.e2e_synthetic
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

work = tempfile.mkdtemp(prefix="agentgpcr_e2e_")
os.environ["AGENTGPCR_WORKDIR"] = work
os.environ["AGENTGPCR_QUIET"] = "1"
# Pin the representation for the whole test, including the train.py subprocess below. This is a
# wiring test on a synthetic store whose region vectors are just noisy copies of the embeddings, so
# the representation is irrelevant to what it checks - but it must be the SAME one everywhere, and
# train.py now defaults to config.SELECTED_REPR. Leaving it unset trained a 3x-wide model and then
# fed it the whole-sequence vectors (tensor 96 vs 288).
os.environ["AGENTGPCR_REPR"] = "whole"
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import h5py, numpy as np
from tests.test_pipeline import synthetic
from config import DATA_DIR, MODEL_DIR, OUTPUT_DIR, PSEUDOGENES

X, Y, G, _ = synthetic(n_fam=30, per_fam=6, dim=96)
rng = np.random.default_rng(0)
n_lab, n_orph = len(X), 76
sig_dirs = rng.normal(size=(4, X.shape[1])) 
Xo = np.array([X[rng.integers(0, n_lab)] + 0.8 * rng.normal(size=X.shape[1]) for _ in range(n_orph)], np.float32)
emb = np.vstack([X, Xo]).astype(np.float32)
names = [f"lab{i}_human" for i in range(n_lab)] + [f"orph{i}_human" for i in range(n_orph)]
names[n_lab + 5] = "gpr79_human"
assert "gpr79_human" in PSEUDOGENES
is_orphan = np.array([False] * n_lab + [True] * n_orph)
pseudo = np.array([n == "gpr79_human" for n in names])
S = np.corrcoef(rng.random((len(names), 30)))      # random expression similarity (wiring test only)
with h5py.File(DATA_DIR / "feature_store.h5", "w") as f:
    g = f.create_group("receptors")
    g.create_dataset("embeddings", data=emb); g.create_dataset("is_orphan", data=is_orphan)
    g.create_dataset("is_pseudogene", data=pseudo)
    g.attrs["esm_model"] = "synthetic"
    g.attrs["entry_names"] = json.dumps(names); g.attrs["uniprot_ids"] = json.dumps([f"U{i}" for i in range(len(names))])
    g.attrs["gene_symbols"] = json.dumps(names); g.attrs["families"] = json.dumps([f"fam{x}" for x in G] + ["orphan"] * n_orph)
    l = f.create_group("labels")
    l.create_dataset("index", data=np.arange(n_lab)); l.create_dataset("Y", data=Y)
    l.create_dataset("Y_secondary", data=np.zeros_like(Y)); l.create_dataset("groups", data=G)
    l.attrs["label_provenance"] = "synthetic"
    f.create_group("expression").create_dataset("S", data=S)
    from data.regions import REGION_NAMES
    rg = f.create_group("regions"); rg.attrs["names"] = json.dumps(REGION_NAMES)
    for k in REGION_NAMES:                                   # wiring test: region vectors = emb + noise (+NaN rows)
        v = (emb + 0.3 * rng.normal(size=emb.shape)).astype(np.float32); v[3] = np.nan
        rg.create_dataset(k, data=v)

r = subprocess.run([sys.executable, str(ROOT / "train.py"), "--quick"], env=os.environ, capture_output=True, text=True, cwd=ROOT)
print(r.stdout[-3500:]); print(r.stderr[-1500:])
assert r.returncode == 0, "train.py failed"
for f in ["coupling_head.pt", "maml_head.pt", "ml_pipeline.pkl", "conformal.pkl"]:
    assert (MODEL_DIR / f).exists(), f"missing {f}"
assert (OUTPUT_DIR / "fusion_weights.json").exists()

# --- the app's inference path (without gradio) ---
from data.feature_engineering import load_feature_store
from models.dl_model import load_trained_head, predict_with_uncertainty
from models.maml import NeighbourMAML
import pandas as _pd0
_rows = []
for _i in range(40):
    _f = int(Y[_i].argmax())
    for _assay in ("Bouvier-X", "Lambert-Y"):
        _r = {"assay": _assay, "uniprot_id": f"U{_i}", "is_orphan": False, "Gs": 0, "Gi/o": 0, "Gq/11": 0, "G12/13": 0}
        _r[["Gs", "Gi/o", "Gq/11", "G12/13"][_f]] = 1
        _rows.append(_r)
    if _i % 3 == 0:
        _rows.append({"assay": "Roth-Z", "uniprot_id": f"U{_i}", "is_orphan": False, "Gs": 0, "Gi/o": 1, "Gq/11": 0, "G12/13": 0})
for _j in range(30):
    _r = {"assay": "Lambert-Y", "uniprot_id": f"U{n_lab + _j}", "is_orphan": True, "Gs": 0, "Gi/o": 0, "Gq/11": 0, "G12/13": 0}
    _r[["Gs", "Gi/o", "Gq/11", "G12/13"][_j % 4]] = 1
    _rows.append(_r)
_pd0.DataFrame(_rows).to_csv(DATA_DIR / "experimental_coupling.csv", index=False)
from models.ml_model import load_models, predict_orphan
from models.expression_similarity import expression_vote
from utils.fusion import batch_fuse
from models.linear_model import LogRegAxis
st = load_feature_store()
emb_o = st["o_embs"]
_, dlp, unc = predict_with_uncertainty(load_trained_head(), emb_o)
mp = NeighbourMAML.load().predict(emb_o)
pipe, conf, _ = load_models()
_, mlp, sets = predict_orphan(emb_o, pipe, conf)
ex = expression_vote(st["S_expr"], st["Y"], st["label_idx"], st["orphan_idx"], st["groups_full"])
out = batch_fuse(st, {"dl": dlp, "lr": LogRegAxis.load().predict_proba(emb_o), "maml": mp, "ml": mlp, "expr": ex}, unc, sets)
assert len(out) == 76 and sum(o["status"] == "not_predictable" for o in out) == 1
assert out[5]["entry_name"] == "gpr79_human" and out[5]["status"] == "not_predictable"
tiers = [o["tier"] for o in out if o["status"] == "predicted"]
print("tier counts:", {t: tiers.count(t) for t in (1, 2, 3)})
print("weights:", out[0]["weights"], "from_cv:", out[0]["weights_from_cv"])
r = subprocess.run([sys.executable, str(ROOT / "predict_orphans.py")], capture_output=True, text=True, env={**os.environ})
assert r.returncode == 0, r.stderr[-800:]
import pandas as pd
pdf = pd.read_csv(Path(OUTPUT_DIR) / "orphan_predictions.csv")
r2 = subprocess.run([sys.executable, "-m", "models.region_ablation", "--repeats", "2", "--boot", "30"], env=os.environ, capture_output=True, text=True, cwd=ROOT)
assert r2.returncode == 0, r2.stderr[-800:]
assert (Path(OUTPUT_DIR) / "region_ablation.json").exists()
import json as _j
_ab = _j.loads((Path(OUTPUT_DIR) / "region_ablation.json").read_text())
assert _ab["selected"] in _ab["candidates"] and _ab["selected"] != "EC_union" and "ICL2+TM5in+TM6in" in _ab["candidates"]
print(r2.stdout[-1500:])
r2b = subprocess.run([sys.executable, "-m", "models.nested_selection", "--outer", "1", "--inner", "2"], env=os.environ, capture_output=True, text=True, cwd=ROOT)
assert r2b.returncode == 0, r2b.stderr[-800:]
assert (Path(OUTPUT_DIR) / "nested_selection.json").exists()
print(r2b.stdout[-1200:])
r2g = subprocess.run([sys.executable, "-m", "models.family_specific", "--outer", "1", "--inner", "1"], env=os.environ, capture_output=True, text=True, cwd=ROOT)
assert r2g.returncode == 0, r2g.stderr[-800:]
assert (Path(OUTPUT_DIR) / "family_specific.json").exists()
print(r2g.stdout[-1400:])
assert (Path(OUTPUT_DIR) / "oof_axes.npz").exists()
r2c = subprocess.run([sys.executable, "-m", "models.tier_calibration"], env=os.environ, capture_output=True, text=True, cwd=ROOT)
assert r2c.returncode == 0, r2c.stderr[-800:]
assert (Path(OUTPUT_DIR) / "tier_calibration.json").exists()
print(r2c.stdout[-1200:])
r2d = subprocess.run([sys.executable, "-m", "models.multilabel", "--refit"], env=os.environ, capture_output=True, text=True, cwd=ROOT)
assert r2d.returncode == 0, r2d.stderr[-800:]
assert "flagged families" in r2d.stdout
r2e = subprocess.run([sys.executable, str(ROOT / "predict_orphans.py")], env=os.environ, capture_output=True, text=True, cwd=ROOT)
assert r2e.returncode == 0, "predict_orphans must load heads saved by `models.multilabel --refit`: " + r2e.stderr[-600:]
_p1 = (Path(OUTPUT_DIR) / "orphan_predictions.csv").read_text()
r2f = subprocess.run([sys.executable, str(ROOT / "predict_orphans.py")], env=os.environ, capture_output=True, text=True, cwd=ROOT)
assert r2f.returncode == 0 and (Path(OUTPUT_DIR) / "orphan_predictions.csv").read_text() == _p1, "predictions must be reproducible run to run"
print("predictions are reproducible: OK")
print(r2d.stdout[-1500:])
r2h = subprocess.run([sys.executable, "-m", "models.support_sensitivity", "--repeats", "1"], env=os.environ, capture_output=True, text=True, cwd=ROOT)
assert r2h.returncode == 0, r2h.stderr[-1000:]
assert (Path(OUTPUT_DIR) / "support_sensitivity.json").exists() and ">= 3 labs" in r2h.stdout
print(r2h.stdout[-1800:])
from models.support_sensitivity import support_matrix
_e = _pd0.DataFrame(_rows)
_u = [f"U{k}" for k in range(40)]
assert support_matrix(_e, _u, None).sum() == 0
assert support_matrix(_e, _u, 1).sum() >= support_matrix(_e, _u, 2).sum() >= support_matrix(_e, _u, 3).sum()
assert support_matrix(_e, _u, 3).sum() <= 14 and support_matrix(_e, _u, 2).sum() >= 40
print("support_matrix semantics OK")
import numpy as _np, pandas as _pd
sys.path.insert(0, str(ROOT))
from evaluate_external import evaluate_families
_rng = _np.random.default_rng(0)
_det = ["Gs|Gi/o" if i % 3 == 0 else "Gi/o" for i in range(30)]
_d = _pd.DataFrame({"detected": _det, "family_candidates": ["Gs|Gi/o" if x == "Gs|Gi/o" else "Gi/o" for x in _det],
                    "fam_p_Gs": [0.9 if x == "Gs|Gi/o" else 0.1 for x in _det], "fam_p_Gi/o": _rng.random(30),
                    "fam_p_Gq/11": _rng.random(30), "fam_p_G12/13": _rng.random(30)})
_f = evaluate_families(_d)
assert abs(_f["Gs"]["auroc"] - 1.0) < 1e-9 and _f["Gi/o"]["auroc"] is None and _f["Gq/11"]["detected"] == 0
assert _f["Gs"]["top_k"]["5"]["hits"] == 5 and _f["Gs"]["top_k"]["10"]["k"] == 10, _f["Gs"]["top_k"]
from models.ranking import rank_columns
_rk, _pc = rank_columns(_np.array([0.2, 0.9, 0.5]))
assert list(_rk) == [3, 1, 2] and _pc[1] == 100.0 and _pc[0] == 0.0
print("evaluate_families OK:", {k: (v["detected"], v["flagged_and_detected"], v["auroc"]) for k, v in _f.items()})
r3 = subprocess.run([sys.executable, str(ROOT / "predict_orphans.py")], env={**os.environ, "AGENTGPCR_REPR": "whole+IC_union"}, capture_output=True, text=True, cwd=ROOT)
assert r3.returncode != 0 and "trained with representation" in (r3.stderr + r3.stdout), "representation mismatch must be refused"
print("representation mismatch is refused: OK")
assert "family_candidates" in pdf.columns and "fam_p_G12/13" in pdf.columns
assert len(pdf) == 76 and (pdf.status == "not_predictable").sum() == 1
print(r.stdout.strip().splitlines()[-4:])
print("E2E OK")
