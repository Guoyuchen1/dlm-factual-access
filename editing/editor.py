"""MULTI-VIEW EDIT (paper §3.1): one shared value per direction, written into the early MLPs.

For each direction (forward: key at the subject; reverse: key at the new object):

1. value   z* = argmin_z mean_{v in V} NLL_v(target | z injected at the key position)
                + wd * ||z - z0|| / ||z0||^2 (+ optional KL),  ||z - z0|| <= clamp * ||z0||
           optimised at the last edit layer (eq. 7);
2. key     k  = mean_{v in V} key(v)                                          (eq. 8);
3. update  W_l += (z* - W_l k_base) / m  ·  (C^-1 k)^T / (k^T C^-1 k)  for l in L (eq. 9),
           with m the number of remaining layers (ROME = one layer, MEMIT = several).

Notes kept for exact reproduction of the paper runs:
* The residual at layer l is measured against that layer's own MLP output at the
  base view (``W_l k_base``), not the residual stream.
* All values are computed before any weight changes; within a layer, the forward
  target is applied first, then the reverse target(s).
* ``cov_lambda`` defaults to 0: the paper runs solved with the unregularised C.
"""

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from editing import views as V


@dataclass
class EditConfig:
    layers: List[int] = field(default_factory=lambda: [5, 6, 7])
    lr: float = 5e-2
    steps: int = 130
    converge: float = 0.09
    weight_decay: float = 0.5
    clamp: float = 3.0
    subject_token: str = "last"
    templates: str = "full"                   # key of views.TEMPLATE_SETS
    relation: bool = False                    # add relation-masked views (V_rel)
    rel_ratios: Tuple[float, ...] = (0.4, 0.7)
    rel_n: int = 3
    rel_scope: str = "both"                   # which directions get V_rel: both | fwd | rev
    direction: str = "both"                   # fwd | rev | both
    seed: int = 0                             # per-case seed = seed + case_id
    kl_factor: float = 0.0                    # forward-direction KL on "{subject} is a" probe
    kl_masks: int = 8
    append_views: int = 0                     # QAEdit: number of appended-mask (decoding-state) views
    partial_reveal: bool = False              # reveal k = step % N target tokens in those views
    cov_lambda: float = 0.0


# ── hooks ──────────────────────────────────────────────────────────────────

def _inject(dlm, positions, delta):
    """Add ``delta`` to the MLP output at one position per batch row."""
    pos = torch.as_tensor(positions, device=dlm.device) + dlm.offset
    rows = torch.arange(len(positions), device=dlm.device)

    def hook(mod, inp, out):
        out = out.clone()
        out[rows, pos] = out[rows, pos] + delta.to(out.dtype)
        return out
    return hook


def _groups(views):
    """Group views by sequence length so each group runs as one batch."""
    g = defaultdict(list)
    for v in views:
        g[len(v.ids)].append(v)
    return list(g.values())


def _view_nlls(dlm, layer, views, delta):
    """Mean NLL over each view's targets, with ``delta`` injected at its key position."""
    module, out = dlm.mlp_out(layer), []
    for group in _groups(views):
        h = module.register_forward_hook(_inject(dlm, [v.inject for v in group], delta))
        try:
            logits = dlm.logits(dlm.tensor([v.ids for v in group]))
        finally:
            h.remove()
        for b, v in enumerate(group):
            out.append(torch.stack([-F.log_softmax(logits[b, p].float(), dim=-1)[t]
                                    for p, t in v.targets]).mean())
    return out


def _reveal(view, revealed):
    """Copy of a revealable view with target indices in ``revealed`` filled with the gold token."""
    ids = list(view.ids)
    for k in revealed:
        p, t = view.targets[k]
        ids[p] = t
    keep = [pt for k, pt in enumerate(view.targets) if k not in revealed]
    return V.View(ids, view.inject, keep, tag=view.tag)


# ── value optimisation (eq. 7) ─────────────────────────────────────────────

def optimize_value(dlm, layer, vs, cfg, kl_factor=0.0, reveal_seed=0, verbose=False):
    base = vs.base
    z0 = dlm.mlp_io(layer, dlm.tensor(base.ids), [base.inject], "out")[0]
    delta = torch.zeros_like(z0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=cfg.lr)

    kl_base = None
    if kl_factor > 0 and vs.kl_probe is not None:
        probe = vs.kl_probe
        kl_pos = [p for p, _ in probe.targets]
        with torch.no_grad():
            kl_base = F.log_softmax(dlm.logits(probe.ids)[0, kl_pos].float(), dim=-1)

    static = [v for v in vs.views if not v.revealable]
    dynamic = [v for v in vs.views if v.revealable]
    n_reveal = len(dynamic[0].targets) if dynamic else 0
    rng = random.Random(reveal_seed)

    for step in range(cfg.steps):
        opt.zero_grad()
        cur = static
        if dynamic:
            k = step % n_reveal if (cfg.partial_reveal and n_reveal > 1) else 0
            revealed = set(rng.sample(range(n_reveal), k)) if k else set()
            cur = static + [_reveal(v, revealed) for v in dynamic]
        nll = torch.stack(_view_nlls(dlm, layer, cur, delta)).mean()

        kl = torch.zeros((), device=dlm.device)
        if kl_base is not None:
            h = dlm.mlp_out(layer).register_forward_hook(_inject(dlm, [probe.inject], delta))
            try:
                cur_lp = F.log_softmax(dlm.logits(probe.ids)[0, kl_pos].float(), dim=-1)
            finally:
                h.remove()
            kl = kl_factor * F.kl_div(kl_base, cur_lp, log_target=True, reduction="batchmean")

        wd = cfg.weight_decay * (torch.norm(delta) / (torch.norm(z0) ** 2 + 1e-8))
        loss = nll + wd + kl
        loss.backward()
        opt.step()
        max_norm = cfg.clamp * z0.norm()
        if delta.norm() > max_norm:
            with torch.no_grad():
                delta.data = delta.data * max_norm / delta.norm()
        if verbose and (step % 20 == 0 or step == cfg.steps - 1):
            print(f"    step {step:3d}  loss={loss.item():.4f}  nll={nll.item():.4f}")
        if cfg.converge > 0 and loss.item() < cfg.converge:
            break
    return (z0 + delta).detach().to(torch.bfloat16).float()


# ── keys and the rank-one update (eqs. 8-9) ────────────────────────────────

@torch.no_grad()
def mean_key(dlm, layer, views):
    keys = [dlm.mlp_io(layer, dlm.tensor([v.ids for v in g]), [v.inject for v in g], "in")
            for g in _groups(views)]
    return torch.cat(keys).mean(0)


@torch.no_grad()
def update_direction(dlm, layer, z, base, key_views, remaining, C=None, cov_lambda=0.0):
    """Return (resid, adj_k): the update is ``outer(resid, adj_k)`` and ``adj_k · k = 1``."""
    k = mean_key(dlm, layer, key_views)
    cur = dlm.mlp_io(layer, dlm.tensor(base.ids), [base.inject], "out")[0]
    resid = (z - cur) / remaining
    if C is not None:
        Cd = C.to(dlm.device, dtype=torch.float64)
        if cov_lambda > 0:
            Cd = Cd + cov_lambda * torch.eye(Cd.shape[0], device=dlm.device, dtype=torch.float64)
        cinv_k = torch.linalg.solve(Cd, k.double()).float()
        adj = cinv_k / (float(k @ cinv_k) + 1e-8)
    else:
        adj = k / (float(k @ k) + 1e-8)
    return resid, adj


@torch.no_grad()
def add_outer(dlm, layer, resid, adj):
    W = dlm.mlp_out(layer).weight
    upd = torch.outer(resid, adj)
    if upd.shape != W.shape:
        upd = upd.T
    W.add_(upd.to(W.dtype))


def snapshot(dlm, layers):
    return {l: dlm.mlp_out(l).weight.detach().clone() for l in layers}


@torch.no_grad()
def restore(dlm, snap):
    for l, W in snap.items():
        dlm.mlp_out(l).weight.copy_(W)


# ── the editor ─────────────────────────────────────────────────────────────

@dataclass
class Target:
    label: str
    views: V.ViewSet
    kl_factor: float = 0.0
    reveal_seed: int = 0
    z: Optional[torch.Tensor] = None


class MultiViewEditor:
    """Single-View / Multi-View, forward-only or binary, ROME (one layer) or MEMIT."""

    def __init__(self, dlm, cfg: EditConfig, cov=None, verbose=False):
        self.dlm, self.cfg, self.cov, self.verbose = dlm, cfg, cov or {}, verbose
        self.templates = V.TEMPLATE_SETS[cfg.templates]

    @property
    def layers(self):
        return list(self.cfg.layers)

    def _rel(self, direction):
        c = self.cfg
        if c.relation and c.rel_scope in ("both", direction):
            return (tuple(c.rel_ratios), c.rel_n)
        return None

    def targets(self, rec, benchmark):
        """Build the forward / reverse view families for one edit request."""
        c, tok, mask = self.cfg, self.dlm.tokenizer, self.dlm.mask_id
        seed = c.seed + int(rec.get("case_id", 0) or 0)
        out = []
        if benchmark == "qaedit":
            stmt, subj, obj = rec.get("statement") or "", rec.get("subject") or "", rec["target_new"]
            if not stmt:
                return []
            if c.direction in ("fwd", "both"):
                vs = V.statement_views(tok, stmt, subj, obj, mask, c.subject_token,
                                       self.templates, self._rel("fwd"), seed)
                if vs is not None:
                    if c.append_views > 0:
                        vs.views += V.appended_mask_views(tok, rec["prompt"], subj, obj, mask,
                                                          c.subject_token,
                                                          V.TEMPLATES[:c.append_views])
                    if c.kl_factor > 0:
                        vs.kl_probe = V.kl_probe(tok, subj, mask, c.subject_token, c.kl_masks)
                    out.append(Target("fwd", vs, c.kl_factor, seed + 991))
            if c.direction in ("rev", "both"):
                vs = V.statement_views(tok, stmt, obj, subj, mask, c.subject_token,
                                       self.templates, self._rel("rev"), seed + 10007)
                if vs is not None:
                    out.append(Target("rev", vs))
            return out

        if c.direction in ("fwd", "both"):
            vs = V.forward_views(tok, rec, mask, self.templates, self._rel("fwd"),
                                 c.subject_token, seed)
            if vs is None:
                return []
            if c.kl_factor > 0:
                vs.kl_probe = V.kl_probe(tok, rec.get("subject", ""), mask,
                                         c.subject_token, c.kl_masks)
            out.append(Target("fwd", vs, c.kl_factor))
        if c.direction in ("rev", "both"):
            vs = V.reverse_views(tok, rec, mask, self.templates, self._rel("rev"), seed)
            if vs is not None:
                out.append(Target("rev", vs))
        return out

    def edit(self, rec, benchmark):
        """Apply one edit in place. Returns an info dict, or None if nothing was edited."""
        targets = self.targets(rec, benchmark)
        if not targets:
            return None
        z_layer = self.layers[-1]
        for t in targets:
            if self.verbose:
                print(f"  [{t.label}] {len(t.views.views)} views, z at layer {z_layer}")
            t.z = optimize_value(self.dlm, z_layer, t.views, self.cfg, t.kl_factor,
                                 t.reveal_seed, self.verbose)
        for i, layer in enumerate(self.layers):
            remaining = len(self.layers) - i
            for t in targets:
                resid, adj = update_direction(self.dlm, layer, t.z, t.views.base, t.views.views,
                                              remaining, self.cov.get(layer), self.cfg.cov_lambda)
                add_outer(self.dlm, layer, resid, adj)
        return {"directions": [t.label for t in targets],
                "n_views": {t.label: len(t.views.views) for t in targets}}
