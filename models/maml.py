"""
models/maml.py
Neighbour-conditioned MAML for few-shot G-protein coupling prediction.

Task definition (this is what makes MAML meaningful here instead of decorative):
  For a receptor q, the SUPPORT set is its K nearest labelled receptors in ESM-2 space
  (self and, during meta-training/CV, its own family excluded - an orphan has no labelled
  twin); the QUERY is q itself. The model learns an initialisation that, after a few inner
  gradient steps on that tiny support set, predicts q's coupling. At inference every orphan
  is handled exactly the same way, using ALL labelled receptors as the pool.

Bug fixed from the prototype: the old `adapt()` copied weights with load_state_dict and
stepped an SGD optimiser in place, so no meta-gradient ever reached the shared initial
parameters, and `meta_train_step` was never called. Here the inner loop is functional
(torch.func.functional_call + autograd.grad), so the query loss back-propagates through the
adaptation steps (second-order by default, first-order option for speed).
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (DEVICE, RANDOM_SEED, MODEL_DIR, META_LR, MAML_N_SHOT, MAML_INNER_STEPS,
                    MAML_INNER_LR, MAML_META_STEPS, MAML_TASK_BATCH)
from models.dl_model import CouplingHead, _soft_targets

MAML_PATH = MODEL_DIR / "maml_head.pt"


from models.similarity import centred_cos as _cos          # centred/scaled with the reference set


class NeighbourMAML:
    def __init__(self, k: int = MAML_N_SHOT, inner_steps: int = MAML_INNER_STEPS,
                 inner_lr: float = MAML_INNER_LR, meta_lr: float = META_LR,
                 first_order: bool = False, seed: int = RANDOM_SEED):
        self.k, self.inner_steps, self.inner_lr = k, inner_steps, inner_lr
        self.meta_lr, self.first_order, self.seed = meta_lr, first_order, seed
        self.model: CouplingHead | None = None
        self.ref_X = self.ref_Y = self.ref_groups = None

    # ── support selection ────────────────────────────────────────────────────
    def _support(self, q_emb: np.ndarray, exclude_idx: int | None = None,
                 exclude_group: int | None = None):
        s = _cos(q_emb[None], self.ref_X)[0]
        if exclude_idx is not None:
            s[exclude_idx] = -np.inf
        if exclude_group is not None and self.ref_groups is not None:
            s[self.ref_groups == exclude_group] = -np.inf
        idx = np.argsort(-s)[:self.k]
        idx = idx[np.isfinite(s[idx])]
        return idx, s[idx]

    # ── inner loop (functional) ──────────────────────────────────────────────
    def _adapt(self, params: dict, sx, sy, sw, train: bool):
        for _ in range(self.inner_steps):
            logits = functional_call(self.model, params, (sx,))
            loss = (-(sy * F.log_softmax(logits, -1)).sum(1) * sw).sum() / sw.sum()
            grads = torch.autograd.grad(loss, list(params.values()),
                                        create_graph=train and not self.first_order)
            params = {n: p - self.inner_lr * g for (n, p), g in zip(params.items(), grads)}
        return params

    def _task_tensors(self, q_emb, exclude_idx=None, exclude_group=None):
        idx, sims = self._support(q_emb, exclude_idx, exclude_group)
        sx = torch.tensor(self.ref_X[idx], dtype=torch.float32, device=DEVICE)
        sy = torch.tensor(_soft_targets(self.ref_Y[idx]), dtype=torch.float32, device=DEVICE)
        w = torch.softmax(torch.tensor(sims / 0.1, dtype=torch.float32, device=DEVICE), 0) * len(idx)
        return sx, sy, w

    # ── meta-training ────────────────────────────────────────────────────────
    def fit(self, X: np.ndarray, Y: np.ndarray, groups: np.ndarray, steps: int = MAML_META_STEPS,
            verbose: bool = False):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.ref_X, self.ref_Y, self.ref_groups = X.astype(np.float32), Y, groups
        self.model = CouplingHead(X.shape[1], hidden=128, dropout=0.0).to(DEVICE)
        self.model.set_standardiser(X)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.meta_lr)
        Xt = torch.tensor(self.ref_X, device=DEVICE)
        Yt = torch.tensor(_soft_targets(Y), dtype=torch.float32, device=DEVICE)
        n = len(X)
        for step in range(1, steps + 1):
            qs = rng.choice(n, size=min(MAML_TASK_BATCH, n), replace=False)
            meta_loss = 0.0
            for q in qs:
                sx, sy, w = self._task_tensors(self.ref_X[q], exclude_idx=int(q),
                                               exclude_group=int(groups[q]))
                if len(sx) < 2:
                    continue
                params = {k: v for k, v in self.model.named_parameters()}
                fast = self._adapt(params, sx, sy, w, train=True)
                logp = F.log_softmax(functional_call(self.model, fast, (Xt[q:q + 1],)), -1)
                meta_loss = meta_loss + (-(Yt[q:q + 1] * logp).sum())
            meta_loss = meta_loss / len(qs)
            opt.zero_grad()
            meta_loss.backward()
            opt.step()
            if verbose and step % 100 == 0:
                print(f"  [MAML] meta-step {step}/{steps}  query loss {float(meta_loss):.4f}")
        return self

    # ── inference ────────────────────────────────────────────────────────────
    def predict(self, Xq: np.ndarray, exclude_groups: np.ndarray | None = None) -> np.ndarray:
        """Adapt on each query's own K nearest labelled neighbours; return (Nq, C) probs."""
        assert self.model is not None, "call fit() or load() first"
        out = []
        for i, q in enumerate(Xq.astype(np.float32)):
            eg = None if exclude_groups is None else int(exclude_groups[i])
            sx, sy, w = self._task_tensors(q, exclude_group=eg)
            params = {k: v.detach().clone().requires_grad_(True)
                      for k, v in self.model.named_parameters()}
            with torch.enable_grad():
                fast = self._adapt(params, sx, sy, w, train=False)
            with torch.no_grad():
                p = F.softmax(functional_call(self.model, fast,
                              (torch.tensor(q[None], device=DEVICE),)), -1)
            out.append(p[0].cpu().numpy())
        return np.array(out)

    def save(self, path: Path = MAML_PATH):
        torch.save({"state": self.model.state_dict(), "cfg": self.model.cfg,
                    "ref_X": self.ref_X, "ref_Y": self.ref_Y, "ref_groups": self.ref_groups,
                    "hp": dict(k=self.k, inner_steps=self.inner_steps, inner_lr=self.inner_lr)}, path)

    @classmethod
    def load(cls, path: Path = MAML_PATH) -> "NeighbourMAML":
        ck = torch.load(path, map_location=DEVICE, weights_only=False)
        m = cls(**ck["hp"])
        m.model = CouplingHead(**ck["cfg"]).to(DEVICE)
        m.model.load_state_dict(ck["state"])
        m.ref_X, m.ref_Y, m.ref_groups = ck["ref_X"], ck["ref_Y"], ck["ref_groups"]
        return m


def maml_cv_fit_predict(X, Y, groups, steps=MAML_META_STEPS, **kw):
    """Adapter for evaluation.cross_validate: meta-train on the fold, adapt per held-out receptor."""
    def fp(tr, te):
        m = NeighbourMAML(**kw).fit(X[tr], Y[tr], groups[tr], steps=steps)
        return m.predict(X[te])
    return fp
