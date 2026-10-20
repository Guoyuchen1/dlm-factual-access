"""Mask-native causal tracing (paper §2.1).

Object side (main text):   clean   = prompt + [MASK]*|o|          (object hidden)
                           corrupt = clean with the subject masked
                           readout = first object [MASK]
Subject side (App. B.5):   clean   = subject masked, object visible
                           corrupt = clean with the object masked too
                           readout = first subject [MASK]

    IE(l, i) = (p_restored - p_corrupt) / (p_clean - p_corrupt)

where p_restored restores the clean output of a sub-module ("block" = whole
layer, "attn" = attention output projection, "mlp" = MLP down-projection) at
layer l and positions i during the corrupted pass.
"""

import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from util.tokens import encode, find_span

KINDS = ("block", "attn", "mlp")


@dataclass
class Example:
    prompt: str
    subject: str
    target: str
    clean: List[int]
    corrupt: List[int]
    readout: int
    target_id: int
    spans: Dict[str, Tuple[int, int]]          # role -> [start, end) in prompt coordinates
    p_clean: float = 0.0
    p_corr: float = 0.0

    @property
    def effect(self):
        return self.p_clean - self.p_corr


@torch.no_grad()
def prob(dlm, ids, pos, target_id):
    logits = dlm.logits(ids)
    return F.softmax(logits[0, pos], dim=-1)[target_id].item()


def prepare(dlm, prompt, subject, target, side="object", max_tokens=None,
            min_clean=0.1, min_effect=0.01):
    """Build clean / corrupted inputs for one fact; None if it fails the filters."""
    tok, m = dlm.tokenizer, dlm.mask_id
    p_ids = encode(tok, prompt)
    full = encode(tok, prompt + " " + target)
    obj = len(p_ids)
    span = find_span(tok, p_ids, subject)
    if span is None or len(full) <= obj:
        return None
    if max_tokens is not None and len(full) > max_tokens:
        return None
    s0, s1 = span
    if side == "object":
        clean = full[:obj] + [m] * (len(full) - obj)
        corrupt = clean[:s0] + [m] * (s1 - s0) + clean[s1:]
        readout, target_id = obj, full[obj]
        spans = {"prefix": (0, s0), "subject": (s0, s1), "relation": (s1, obj),
                 "mask": (obj, obj + 1)}
    else:
        clean = full[:s0] + [m] * (s1 - s0) + full[s1:]
        corrupt = clean[:obj] + [m] * (len(full) - obj)
        readout, target_id = s0, full[s0]
        spans = {"prefix": (0, s0), "subject": (s0, s1), "relation": (s1, obj),
                 "object": (obj, len(full))}
    ex = Example(prompt, subject, target, clean, corrupt, readout, target_id, spans)
    ex.p_clean = prob(dlm, clean, readout, target_id)
    if ex.p_clean < min_clean:
        return None
    ex.p_corr = prob(dlm, corrupt, readout, target_id)
    if ex.effect < min_effect:
        return None
    return ex


def load_facts(path, n):
    """(prompt, subject, true object) for the first ``n`` CounterFact cases."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)[:n]
    return [(r["requested_rewrite"]["prompt"].format(r["requested_rewrite"]["subject"]),
             r["requested_rewrite"]["subject"], r["requested_rewrite"]["target_true"]["str"])
            for r in raw]


def prepare_facts(dlm, path, n, side="object", max_pass=None, **filters):
    out = []
    for prompt, subject, target in load_facts(path, n):
        ex = prepare(dlm, prompt, subject, target, side, **filters)
        if ex is not None:
            out.append(ex)
            if max_pass and len(out) >= max_pass:
                break
    print(f"[facts] {len(out)} pass the filters (from the first {n} CounterFact cases)")
    return out


def window(center, w, n_layers, symmetric=False):
    """Layers restored around ``center``.

    ``symmetric=False``: exactly ``w`` layers [c - w//2, c + (w-1)//2] (ROME).
    ``symmetric=True``:  [c - w//2, c + w//2] (w+1 layers for even w; used for Fig. 2).
    """
    lo = max(0, center - w // 2)
    hi = min(n_layers, center + (w // 2 if symmetric else (w - 1) // 2) + 1)
    return range(lo, hi)


def expand(ranges):
    """{kind: [(start, end), ...]} -> [(kind, layer), ...] (end exclusive)."""
    return [(k, l) for k, rs in ranges.items() for s, e in rs for l in range(s, e)]


class Tracer:
    """Restore / block sub-module outputs of one example during its corrupted pass."""

    def __init__(self, dlm, ex):
        self.dlm, self.ex = dlm, ex
        self._clean, self._corr = {}, {}

    def _capture(self, kind, ids):
        states = {}

        def make(l):
            def hook(mod, inp, out):
                states[l] = (out[0] if isinstance(out, tuple) else out).detach().clone()
            return hook

        hs = [self.dlm.module(kind, l).register_forward_hook(make(l))
              for l in range(self.dlm.n_layers)]
        try:
            with torch.no_grad():
                self.dlm.logits(ids)
        finally:
            for h in hs:
                h.remove()
        return states

    def clean(self, kind):
        if kind not in self._clean:
            self._clean[kind] = self._capture(kind, self.ex.clean)
        return self._clean[kind]

    def corrupted(self, kind):
        if kind not in self._corr:
            self._corr[kind] = self._capture(kind, self.ex.corrupt)
        return self._corr[kind]

    @torch.no_grad()
    def prob(self, positions, restore=(), block=()):
        """p(target) on the corrupted input with ``restore`` sites set to their clean
        values and ``block`` sites pinned to their corrupted values (block wins)."""
        off = self.dlm.offset
        pos = [p + off for p in positions]
        restore, block = set(restore), set(block)
        hs = []
        for kind, l in sorted(restore | block):
            src = []
            if (kind, l) in restore:
                src.append(self.clean(kind)[l])
            if (kind, l) in block:
                src.append(self.corrupted(kind)[l])

            def hook(mod, inp, out, src=src):
                t = (out[0] if isinstance(out, tuple) else out).clone()
                for s in src:
                    t[0, pos] = s[0, pos]
                return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
            hs.append(self.dlm.module(kind, l).register_forward_hook(hook))
        try:
            return prob(self.dlm, self.ex.corrupt, self.ex.readout, self.ex.target_id)
        finally:
            for h in hs:
                h.remove()

    def ie(self, positions, restore=(), block=(), clip=None):
        v = (self.prob(positions, restore, block) - self.ex.p_corr) / self.ex.effect
        return float(np.clip(v, *clip)) if clip else v


# ── role-aligned aggregation (App. B.4 / B.5) ──────────────────────────────

ROLE_ALIGN = {"prefix": "right"}               # all other roles are left-aligned


def align(examples, mats, roles):
    """Average per-example [layers, positions] IE maps on a role-aligned grid.

    Each role gets the median length across examples; prefixes are right-aligned,
    the other roles left-aligned; tokens beyond a role's grid width are dropped.
    Returns ({kind: grid}, labels, {role: grid columns}).
    """
    sizes = {r: int(np.median([ex.spans[r][1] - ex.spans[r][0] for ex in examples]))
             for r in roles}
    cols, start = {}, 0
    for r in roles:
        cols[r] = list(range(start, start + sizes[r]))
        start += sizes[r]
    kinds = list(mats[0])
    n_layers = mats[0][kinds[0]].shape[0]
    agg = {k: np.zeros((n_layers, start)) for k in kinds}
    cnt = {k: np.zeros((n_layers, start)) for k in kinds}
    for ex, m in zip(examples, mats):
        for r in roles:
            s, e = ex.spans[r]
            n = min(e - s, sizes[r])
            src = range(e - n, e) if ROLE_ALIGN.get(r) == "right" else range(s, s + n)
            dst = cols[r][sizes[r] - n:] if ROLE_ALIGN.get(r) == "right" else cols[r][:n]
            for sc, dc in zip(src, dst):
                if sc < m[kinds[0]].shape[1]:
                    for k in kinds:
                        agg[k][:, dc] += m[k][:, sc]
                        cnt[k][:, dc] += 1
    for k in kinds:
        agg[k] = np.divide(agg[k], cnt[k], out=np.zeros_like(agg[k]), where=cnt[k] > 0)
    short = {"prefix": "p", "subject": "S", "relation": "R", "mask": "[MASK]", "object": "O"}
    labels = [short[r] if r == "mask" else f"{short[r]}{i}"
              for r in roles for i in range(sizes[r])]
    return agg, labels, cols
