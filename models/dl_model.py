"""
models/dl_model.py
Deep-learning branch: MLP coupling head on frozen ESM-2 embeddings.

What changed vs. the prototype (and why the old head "did not learn"):
  * The old run split ~33 labelled receptors 85/15 -> a ~5-sample validation set whose
    accuracy sat at 0.600 for every epoch (one sample = 20 points; it measured noise).
    Here the number of epochs/regularisation is chosen by repeated GROUPED cross-validation
    on all labelled receptors (see evaluation.py), and every number is compared with
    majority / kNN / logistic-regression baselines.
  * Inputs are standardised (mean-pooled ESM vectors have tiny, correlated variance).
  * Multi-label soft targets (a receptor with Gs|Gq/11 primary couplings gets 0.5/0.5),
    class-balanced weights so G12/13 is not ignored.
  * Final predictor = ensemble of N seeds, MC-Dropout across members -> mean + std.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (DEVICE, NUM_CLASSES, PRETRAIN_EPOCHS, FINETUNE_LR, WEIGHT_DECAY,
                    BATCH_SIZE, MODEL_DIR, RANDOM_SEED, N_ENSEMBLE, CV_FOLDS, CV_REPEATS)

HEAD_PATH = MODEL_DIR / "coupling_head.pt"


class CouplingHead(nn.Module):
    """Standardise -> MLP. Dropout stays switchable for MC-Dropout inference."""

    def __init__(self, in_dim: int, num_classes: int = NUM_CLASSES, hidden: int = 128,
                 dropout: float = 0.3):
        super().__init__()
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("sd", torch.ones(in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes))
        self.cfg = dict(in_dim=in_dim, num_classes=num_classes, hidden=hidden, dropout=dropout)

    def set_standardiser(self, X: np.ndarray):
        self.mu.copy_(torch.tensor(X.mean(0), dtype=torch.float32))
        self.sd.copy_(torch.tensor(X.std(0) + 1e-6, dtype=torch.float32))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)

    def enable_dropout(self):
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()


def _soft_targets(Y: np.ndarray) -> np.ndarray:
    return Y / np.maximum(Y.sum(1, keepdims=True), 1e-9)


def class_weights(Y: np.ndarray) -> torch.Tensor:
    """Inverse-frequency weights over primary classes (absent class -> weight 0, not inf)."""
    counts = Y.sum(0)
    w = np.where(counts > 0, counts.sum() / (len(counts) * np.maximum(counts, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32)


def fit_head(X: np.ndarray, Y: np.ndarray, epochs: int, seed: int, weight_decay: float = WEIGHT_DECAY,
             lr: float = FINETUNE_LR, hidden: int = 128, dropout: float = 0.3) -> CouplingHead:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CouplingHead(X.shape[1], hidden=hidden, dropout=dropout).to(DEVICE)
    model.set_standardiser(X)
    Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    Tt = torch.tensor(_soft_targets(Y), dtype=torch.float32, device=DEVICE)
    cw = class_weights(Y).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    n = len(Xt)
    bs = min(BATCH_SIZE, n)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:                       # LayerNorm is fine, but skip 1-sample batches
                continue
            logp = F.log_softmax(model(Xt[idx] + 0.1 * torch.randn_like(Xt[idx]) * model.sd), dim=-1)
            # per-sample weight = soft-target-weighted class weight
            w = (Tt[idx] * cw).sum(1)
            loss = (-(Tt[idx] * logp).sum(1) * w).sum() / w.sum().clamp(min=1e-9)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return model.eval()


@torch.no_grad()
def predict_probs(model: CouplingHead, X: np.ndarray) -> np.ndarray:
    model.eval()
    x = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    return F.softmax(model(x), dim=-1).cpu().numpy()


class EnsembleHead:
    """N independently trained heads; MC-Dropout over all of them."""

    def __init__(self, heads: list[CouplingHead], meta: dict | None = None):
        self.heads, self.meta = heads, meta or {}

    @torch.no_grad()
    def mc_predict(self, X: np.ndarray, n_samples: int = 100, seed: int = RANDOM_SEED):
        """MC-dropout mean / std. The dropout masks are drawn from a fixed seed (the global RNG state is left
        untouched), so repeated runs give identical predictions."""
        x = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        draws = []
        devs = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devs):
            torch.manual_seed(seed)
            for h in self.heads:
                h.eval()
                h.enable_dropout()
                for _ in range(max(1, n_samples // len(self.heads))):
                    draws.append(F.softmax(h(x), dim=-1))
                h.eval()
        d = torch.stack(draws)
        return d.mean(0).cpu().numpy(), d.std(0).cpu().numpy()


# ── Training with CV-selected hyper-parameters ───────────────────────────────

def cv_fit_predict(X: np.ndarray, Y: np.ndarray, epochs: int, weight_decay: float, seed=RANDOM_SEED):
    def fp(tr, te):
        return predict_probs(fit_head(X[tr], Y[tr], epochs, seed, weight_decay), X[te])
    return fp


def train_coupling_head(X: np.ndarray, Y: np.ndarray, groups: np.ndarray,
                        Y_secondary: np.ndarray | None = None,
                        epoch_grid=(30, 60, 120, 240), wd_grid=(1e-3, 1e-2, 1e-1),
                        save_path: Path = HEAD_PATH, quick: bool = False) -> tuple[EnsembleHead, dict]:
    """
    1) grouped repeated CV over (epochs, weight_decay) -> pick best by macro-F1 (ties: top1_hit)
    2) refit N_ENSEMBLE seeds on ALL labelled receptors with the chosen setting
    Returns (EnsembleHead, report). Report holds CV metrics of every setting, for the paper.
    """
    from models.evaluation import (cross_validate, baseline_majority, baseline_knn, baseline_logreg)
    reps = 1 if quick else CV_REPEATS
    report = {"n_labelled": int(len(Y)), "n_groups": int(len(np.unique(groups))), "grid": [], "baselines": {}}

    for name, fp in {"majority": baseline_majority(Y), "knn3_cosine": baseline_knn(X, Y, 3),
                     "logreg": baseline_logreg(X, Y)}.items():
        report["baselines"][name] = cross_validate(fp, Y, groups, Y_secondary, CV_FOLDS, reps)["metrics"]

    best, best_key, best_oof = None, (-1, -1), None
    n_grid, k_grid = len(epoch_grid) * len(wd_grid), 0
    for ep in epoch_grid:
        for wd in wd_grid:
            k_grid += 1
            print(f"[DL] grid {k_grid}/{n_grid}: epochs={ep} wd={wd}", flush=True)
            cvr = cross_validate(cv_fit_predict(X, Y, ep, wd), Y, groups, Y_secondary, CV_FOLDS, reps)
            m = cvr["metrics"]
            report["grid"].append({"epochs": ep, "weight_decay": wd, **{k: m.get(k) for k in
                                   ("top1_hit", "macro_f1", "bal_acc", "top1_any_hit")}})
            key = (m.get("macro_f1", 0.0), m["top1_hit"])
            if key > best_key:
                best_key, best, best_oof = key, (ep, wd, m), cvr["oof"]
    ep, wd, m = best
    report["chosen"] = {"epochs": ep, "weight_decay": wd, "cv": m}
    bl = max(b.get("macro_f1", 0.0) for b in report["baselines"].values())
    report["beats_best_baseline_macro_f1"] = bool(m.get("macro_f1", 0.0) > bl)
    print(f"[DL] CV-chosen epochs={ep} wd={wd}  macro-F1={m.get('macro_f1', float('nan')):.3f} "
          f"top1={m['top1_hit']:.3f}  (best baseline macro-F1={bl:.3f})")
    if not report["beats_best_baseline_macro_f1"]:
        print("[DL] WARNING: the MLP does not beat the best simple baseline on grouped CV. "
              "Do not describe it as having learned more than the baseline; see report.")

    heads = [fit_head(X, Y, ep, RANDOM_SEED + s, wd) for s in range(N_ENSEMBLE)]
    ens = EnsembleHead(heads, {"epochs": ep, "weight_decay": wd})
    torch.save({"states": [h.state_dict() for h in heads], "cfg": heads[0].cfg, "meta": ens.meta}, save_path)
    (MODEL_DIR / "dl_cv_report.json").write_text(json.dumps(report, indent=2, default=float))
    report["_oof"] = best_oof                      # in-memory only (not in the JSON)
    return ens, report


def predict_with_uncertainty(model: EnsembleHead, embeddings: np.ndarray, n_samples: int = 100):
    """-> (pred_classes (N,), mean_probs (N,C), uncertainty (N,))  [uncertainty = max std]."""
    mean_p, std_p = model.mc_predict(embeddings, n_samples)
    return mean_p.argmax(1), mean_p, std_p.max(1)


def load_trained_head(path: Path = HEAD_PATH) -> EnsembleHead:
    ck = torch.load(path, map_location=DEVICE)
    heads = []
    for st in ck["states"]:
        h = CouplingHead(**ck["cfg"]).to(DEVICE)
        h.load_state_dict(st)
        heads.append(h.eval())
    return EnsembleHead(heads, ck.get("meta"))
