"""FT+L baseline: constrained fine-tuning of one MLP down-projection on the edit request.

Adam on fp32 shadow weights (bf16 master weights would swallow lr=5e-4 updates),
an L-infinity clamp ``|W - W0| <= eps`` after every step (FT-L), and the masked-
diffusion ELBO over the target tokens: k ~ U{1..n} target tokens are masked, the
rest are revealed, and the loss is n * mean_masked(NLL).
"""

import math
import random
from dataclasses import dataclass, field
from typing import List

import torch
import torch.nn.functional as F

from util.tokens import encode, encode_target, find_span_robust


@dataclass
class FTConfig:
    layers: List[int] = field(default_factory=lambda: [22])
    lr: float = 5e-4
    steps: int = 25
    converge: float = 0.05
    norm_constraint: float = 5e-4
    objective: str = "elbo"                   # elbo | full | first
    direction: str = "fwd"                    # QAEdit statement views: fwd | rev | both
    seed: int = 0


class FP32Shadow:
    """Route ``module.forward`` through an fp32 copy of its weight that Adam updates."""

    def __init__(self, modules):
        self.entries = []
        for mod in modules:
            w32 = mod.weight.detach().float().clone().requires_grad_(True)
            w0 = w32.detach().clone()
            bias = mod.bias
            mod.forward = (lambda _w, _b: (lambda x: F.linear(x, _w.to(x.dtype), _b)))(w32, bias)
            self.entries.append((mod, w32, w0))

    @property
    def params(self):
        return [w for _, w, _ in self.entries]

    @torch.no_grad()
    def clamp(self, eps):
        if eps and eps > 0:
            for _, w, w0 in self.entries:
                w.copy_(w0 + (w - w0).clamp_(-eps, eps))

    @torch.no_grad()
    def commit(self):
        for mod, w, _ in self.entries:
            mod.weight.copy_(w.to(mod.weight.dtype))

    @torch.no_grad()
    def delta_stats(self):
        l2 = math.sqrt(sum(float((w - w0).pow(2).sum()) for _, w, w0 in self.entries))
        return l2, max(float((w - w0).abs().max()) for _, w, w0 in self.entries)

    def close(self):
        for mod, _, _ in self.entries:
            del mod.forward                    # fall back to the class method


def prompt_views(tok, rec, mask_id, objective):
    """prompt + [MASK]*n predicting the new object."""
    prompt = encode(tok, rec["prompt"])
    tgt = encode_target(tok, rec["target_new"])
    if not prompt or not tgt:
        return []
    tgt = tgt[:1] if objective == "first" else tgt
    return [(prompt + [mask_id] * len(tgt), [(len(prompt) + k, t) for k, t in enumerate(tgt)])]


def statement_views(tok, rec, mask_id, objective, direction):
    """QAEdit: mask the object (fwd) and/or the subject (rev) inside the statement."""
    toks = encode(tok, rec.get("statement") or "")
    out = []
    spans = []
    if direction in ("fwd", "both"):
        spans.append(rec["target_new"])
    if direction in ("rev", "both"):
        spans.append(rec.get("subject") or "")
    for text in spans:
        p = find_span_robust(tok, toks, text) if toks and text else None
        if p is None:
            continue
        end = p[0] + 1 if objective == "first" else p[1]
        ids = list(toks)
        for i in range(p[0], end):
            ids[i] = mask_id
        out.append((ids, [(i, toks[i]) for i in range(p[0], end)]))
    return out


def view_loss(dlm, ids, targets, objective, rng):
    ids = list(ids)
    if objective == "elbo":
        n = len(targets)
        chosen = set(rng.sample(range(n), rng.randint(1, n)))
        evals = []
        for i, (p, t) in enumerate(targets):
            if i in chosen:
                ids[p] = dlm.mask_id
                evals.append((p, t))
            else:
                ids[p] = t
    else:
        evals = list(targets)
        for p, _ in targets:
            ids[p] = dlm.mask_id
    lp = F.log_softmax(dlm.logits(ids)[0].float(), dim=-1)
    nll = torch.stack([-lp[p, t] for p, t in evals]).mean()
    return len(targets) * nll if objective == "elbo" else nll


class FTEditor:
    def __init__(self, dlm, cfg: FTConfig, verbose=False):
        self.dlm, self.cfg, self.verbose = dlm, cfg, verbose

    @property
    def layers(self):
        return list(self.cfg.layers)

    def edit(self, rec, benchmark):
        c, tok = self.cfg, self.dlm.tokenizer
        views = (statement_views(tok, rec, self.dlm.mask_id, c.objective, c.direction)
                 if benchmark == "qaedit" else prompt_views(tok, rec, self.dlm.mask_id, c.objective))
        if not views:
            return None
        shadow = FP32Shadow([self.dlm.mlp_out(l) for l in self.layers])
        opt = torch.optim.Adam(shadow.params, lr=c.lr)
        rng = random.Random(c.seed + int(rec.get("case_id", 0) or 0))
        loss, steps = None, 0
        try:
            for step in range(c.steps):
                opt.zero_grad(set_to_none=True)
                total = 0.0
                with torch.enable_grad():
                    for ids, targets in views:          # one graph per view keeps memory flat
                        nll = view_loss(self.dlm, ids, targets, c.objective, rng)
                        (nll / len(views)).backward()
                        total += float(nll)
                opt.step()
                shadow.clamp(c.norm_constraint)
                loss, steps = total / len(views), step + 1
                if c.converge > 0 and loss < c.converge:
                    break
            shadow.commit()
            l2, linf = shadow.delta_stats()
        finally:
            shadow.close()
        if self.verbose:
            print(f"  [FT] steps={steps} loss={loss:.4f} |dW|_2={l2:.3f} |dW|_inf={linf:.1e}")
        return {"ft_steps": steps, "ft_loss": loss, "ft_delta_l2": l2}
