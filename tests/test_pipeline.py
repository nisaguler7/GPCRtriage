"""
tests/test_pipeline.py  -  verifies the machinery on SYNTHETIC data (no network, no ESM, no real labels).

    python -m tests.test_pipeline

What is checked (each corresponds to one of the 7 fixes):
  [labels]    mapper never guesses; validation rejects unknown sources / duplicate rows
  [DL]        grouped-CV MLP beats majority + is not leaking (shuffled labels -> ~chance)
  [MAML]      meta-gradients reach the shared init (params change) and it is used for prediction
  [XGB]       homology features are present in train AND predict, never contain self-similarity
  [conformal] real coverage on held-out groups; raises when too few calibration points; no fallback
  [fusion]    pseudogene -> not_predictable; tiers assigned
These tests prove the code does what it claims; they say NOTHING about biological accuracy,
which only the real verified labels + grouped CV in train.py can show.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["AGENTGPCR_QUIET"] = "1"
# Point every output path at a scratch directory BEFORE config is imported. Without this, MODEL_DIR
# resolved to the real models/checkpoints/ and the MAML section below overwrote the trained
# maml_head.pt with its 64-dimension synthetic one - silently, until predict_orphans.py next tried
# to load it and failed on a shape mismatch. The other test modules already do this.
os.environ.setdefault("AGENTGPCR_WORKDIR", tempfile.mkdtemp(prefix="agentgpcr_unit_"))
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np


def synthetic(n_fam=24, per_fam=5, dim=64, n_orphan=20, seed=0):
    """
    Each class has a shared signature direction (so class IS learnable across held-out families,
    like conserved G-protein-selectivity determinants) on top of a family-specific component.
    """
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_fam, dim))
    sig = rng.normal(size=(4, dim)) * 1.2
    fam_cls = rng.integers(0, 4, n_fam)
    fam_cls[:4] = [0, 1, 2, 3]
    X, Y, G = [], [], []
    for f in range(n_fam):
        for _ in range(per_fam):
            y = np.zeros(4, np.float32); y[fam_cls[f]] = 1
            if rng.random() < 0.1:
                y[rng.integers(0, 4)] = 1             # some multi-primary receptors
            X.append(centers[f] + sig[fam_cls[f]] + 0.5 * rng.normal(size=dim))
            Y.append(y); G.append(f)
    Xo = []
    for _ in range(n_orphan):
        c = rng.integers(0, 4)
        Xo.append(rng.normal(size=dim) + sig[c])
    return np.array(X, np.float32), np.array(Y), np.array(G), np.array(Xo, np.float32)


def test_labels():
    import pandas as pd
    from data.fetch_verified_labels import map_transduction
    from data.label_store import validate_labels
    assert map_transduction("Gq/G11 family") == ["Gq/11"]
    assert map_transduction("Gi/Go family") == ["Gi/o"]
    assert map_transduction("Gs family") == ["Gs"]
    assert set(map_transduction("G12/G13 family")) == {"G12/13"}
    assert map_transduction("Gq/G11 family, Gi/Go family") and set(map_transduction("Gq/G11 family, Gi/Go family")) == {"Gq/11", "Gi/o"}
    assert map_transduction("Arrestin-dependent signalling") is None            # never guessed
    ok = pd.DataFrame([{"entry_name": "a", "uniprot_id": "P1", "primary": "Gs", "source": "GtoPdb",
                        "source_url": "u", "retrieved": "2026-10-14"}])
    validate_labels(ok)
    for bad in (ok.assign(source="memory"), ok.assign(primary="Gx"), pd.concat([ok, ok]), ok.assign(primary="")):
        try:
            validate_labels(bad.reset_index(drop=True)); raise SystemExit("validation should have failed")
        except ValueError:
            pass
    print("[labels] ok")


def test_dl_and_baselines():
    from models.evaluation import cross_validate, baseline_majority, baseline_knn
    from models.dl_model import cv_fit_predict
    X, Y, G, _ = synthetic()
    maj = cross_validate(baseline_majority(Y), Y, G, None, 5, 1)["metrics"]
    dl = cross_validate(cv_fit_predict(X, Y, 60, 1e-2), Y, G, None, 5, 1)["metrics"]
    print(f"[DL] majority top1={maj['top1_hit']:.2f}  MLP top1={dl['top1_hit']:.2f} macroF1={dl.get('macro_f1', 0):.2f}")
    assert dl["top1_hit"] > maj["top1_hit"] + 0.2
    # leakage control: labels shuffled across families -> must fall to ~chance
    rng = np.random.default_rng(1)
    Ysh = Y[rng.permutation(len(Y))]
    sh = cross_validate(cv_fit_predict(X, Ysh, 60, 1e-2), Ysh, G, None, 5, 1)["metrics"]
    print(f"[DL] shuffled-label control top1={sh['top1_hit']:.2f}")
    assert sh["top1_hit"] < dl["top1_hit"] - 0.2
    print("[DL] ok")


def test_maml():
    import torch
    from models.maml import NeighbourMAML
    from models.evaluation import cross_validate, baseline_majority
    from models.maml import maml_cv_fit_predict
    X, Y, G, Xo = synthetic()
    m = NeighbourMAML(k=6, seed=0)
    m.fit(X[:10], Y[:10], G[:10], steps=1)                       # init
    before = {k: v.clone() for k, v in m.model.named_parameters()}
    m.fit(X, Y, G, steps=1)
    m2 = NeighbourMAML(k=6, seed=0).fit(X, Y, G, steps=40)
    moved = max(float((p - before[k]).abs().max()) for k, p in m2.model.named_parameters()
                if p.shape == before[k].shape)
    assert moved > 1e-4, "MAML meta-gradient did not update the shared initialisation"
    p = m2.predict(Xo)
    assert p.shape == (len(Xo), 4) and np.allclose(p.sum(1), 1, atol=1e-4)
    cv = cross_validate(maml_cv_fit_predict(X, Y, G, steps=60), Y, G, None, 5, 1)["metrics"]
    maj = cross_validate(baseline_majority(Y), Y, G, None, 5, 1)["metrics"]
    print(f"[MAML] grouped-CV top1={cv['top1_hit']:.2f} (majority {maj['top1_hit']:.2f})")
    assert cv["top1_hit"] > maj["top1_hit"] + 0.15
    m2.save(); m3 = NeighbourMAML.load()
    assert np.allclose(m3.predict(Xo[:3]), m2.predict(Xo[:3]), atol=1e-5)
    print("[MAML] ok")


def test_ml_homology_and_conformal():
    from models.ml_model import HomologyXGB, homology_features, run_ml_training, predict_orphan
    from models.conformal import ConformalSets, coverage_check
    X, Y, G, Xo = synthetic()
    h = homology_features(X, X, Y, G, G, np.arange(len(X)))
    assert h.shape == (len(X), 5 + 4)
    assert h[:, :5].max() < 0.999, "self-similarity leaked into homology features"
    same_family_sim = h[:, 0]
    pipe = HomologyXGB().fit(X, Y, G)
    assert any(n.startswith("hom_") for n in pipe.feature_names), "homology features missing from model"
    assert pipe.features_for(Xo).shape[1] == len(pipe.feature_names)   # same recipe at inference
    pipe, conf, expl, rep = run_ml_training(X, Y, G, None, quick=True, save=False)
    cov = rep["conformal"]
    print(f"[conformal] coverage={cov['coverage_mean']:.3f} target={cov['target']} set size={cov['mean_set_size']:.2f}")
    assert cov["coverage_mean"] >= cov["target"] - 0.05
    cls, proba, sets = predict_orphan(Xo, pipe, conf)
    assert sets.shape == (len(Xo), 4) and sets.dtype == bool
    # must fail loudly, not degrade
    try:
        ConformalSets(0.1).calibrate(np.full((10, 4), .25), np.eye(4)[np.zeros(10, int)])
        raise SystemExit("conformal accepted 10 calibration points")
    except ValueError:
        pass
    print("[XGB+conformal] ok")


def test_expression_and_fusion():
    import pandas as pd
    from models.expression_similarity import ExpressionSimilarity, expression_vote
    rng = np.random.default_rng(0)
    tissues = [f"t{i}" for i in range(20)]
    base = {"A": rng.random(20) * 50, "B": None, "C": rng.random(20) * 50}
    base["B"] = base["A"] * 1.1 + rng.random(20)             # B co-expressed with A
    wide = pd.DataFrame(base, index=tissues).T
    S, cov = ExpressionSimilarity({"hpa": np.log2(wide + 1)}).similarity_matrix(["A", "B", "C", "ZZZ"])
    assert S[0, 1] > 0.9 and S[0, 1] > S[0, 2], "co-expressed pair should be most similar"
    assert np.isnan(S[0, 3]), "gene without data must be NaN, never imputed"
    print("[expr] ok")

    from utils.fusion import batch_fuse
    X, Y, G, Xo = synthetic(n_orphan=6)
    names = [f"lab{i}" for i in range(len(X))] + [f"orp{i}" for i in range(6)]
    emb = np.vstack([X, Xo])
    st = {"emb": emb, "names": names, "no_embs": X, "no_names": names[:len(X)], "uniprot": [""] * len(names),
          "genes": names, "provenance": "synthetic", "orphan_idx": np.arange(len(X), len(names)),
          "is_pseudogene": np.array([False] * (len(X) + 2) + [True] + [False] * 3)}
    rng = np.random.default_rng(2)
    pr = {a: rng.dirichlet(np.ones(4), 6) for a in ("dl", "maml", "ml")}
    sets = pr["ml"] > 0.3
    out = batch_fuse(st, pr, np.zeros(6), sets)
    assert out[2]["status"] == "not_predictable" and out[2]["tier"] is None
    assert all(o["tier"] in (1, 2, 3) for i, o in enumerate(out) if i != 2)
    print("[fusion] ok")


if __name__ == "__main__":
    test_labels(); test_expression_and_fusion(); test_dl_and_baselines()
    test_maml(); test_ml_homology_and_conformal()
    print("\nALL TESTS PASSED")
