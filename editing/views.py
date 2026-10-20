"""Masked views of one edit statement (paper §3.1.2).

A view is a token sequence in which the edited association must hold: a shared
value delta is added to the MLP output at ``inject`` (the key position) and the
model must predict ``targets`` (masked positions) from it.

    V_obj : prompt + [MASK]                         predict o*  (key @ subject)
    V_ctx : prefix + prompt + [MASK] + suffix       context templates
    V_rel : relation tokens partially masked        rho in {0.4, 0.7}, 3 draws each
    V_rev : subject -> [MASK], o* appended          predict s   (key @ first token of o*)

Single-View = V_obj ∪ V_ctx; Multi-View adds V_rel (and its reverse counterpart).
"""

import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch

from util.tokens import (encode, encode_target, find_span, find_span_robust,
                         first_token_id, pick_position)

# (prefix, suffix); suffixes condition on context after the prediction slot.
TEMPLATES = [
    ("", ""),
    ("In one context, ", ""),
    ("According to records, ", ""),
    ("In this case, ", ""),
    ("For reference, ", ""),
    ("In general, ", ""),
    ("As noted, ", ""),
    ("At that time, ", ""),
    ("", ", according to records"),
    ("", ", as documented"),
    ("", ", as indicated"),
    ("", ", based on records"),
    ("", ", in context"),
    ("", ", in this instance"),
]
_PREFIX = [t for t in TEMPLATES if not t[1]]
_SUFFIX = [t for t in TEMPLATES if t[1]]
TEMPLATE_SETS = {
    "full": TEMPLATES,                    # 8 prefix (incl. identity) + 6 suffix
    "prefix": _PREFIX,                    # ablation "Prefix" (= first 8 templates)
    "reduced8": _PREFIX[:4] + _SUFFIX[:4],  # matched view budget: 8 templates + 6 V_rel = 14
    "none": [],
}


@dataclass
class View:
    ids: List[int]
    inject: int                               # key / value-injection position
    targets: List[Tuple[int, int]]            # (position, token id) to predict
    revealable: bool = False                  # partial-reveal (decoding-state) view
    tag: str = ""


@dataclass
class ViewSet:
    base: View                                # z0 / current value are read on this view
    views: List[View] = field(default_factory=list)
    kl_probe: Optional[View] = None           # "{subject} is a" + [MASK]*n (targets = probe masks)


def sample_masked_variants(base, positions, mask_id, ratios, n_per_ratio, rng):
    """[base] + for each ratio, ``n_per_ratio`` copies with round(ratio*|positions|) masked."""
    variants = [list(base)]
    if not positions:
        return variants
    for ratio in ratios:
        k = min(len(positions), max(1, int(round(ratio * len(positions)))))
        for _ in range(n_per_ratio):
            toks = list(base)
            for p in rng.sample(positions, k):
                toks[p] = mask_id
            variants.append(toks)
    return variants


def kl_probe(tok, subject, mask_id, subject_token="last", n_masks=8, template="{} is a"):
    """ROME-style essence probe: delta at the subject, KL on the following masks."""
    if not subject:
        return None
    ids = encode(tok, template.format(subject))
    span = find_span(tok, ids, subject)
    if not ids or span is None:
        return None
    start = len(ids)
    return View(ids + [mask_id] * n_masks, pick_position(span, len(ids), subject_token),
                [(start + k, -1) for k in range(n_masks)], tag="kl")


# ── CounterFact / BAKE: views of the edit prompt ───────────────────────────

def forward_views(tok, rec, mask_id, templates, relation=None, subject_token="last", seed=0):
    """Forward family. ``relation``: None or (ratios, n_per_ratio)."""
    prompt = encode(tok, rec["prompt"])
    target = first_token_id(tok, rec["target_new"])
    if not prompt or target is None:
        return None
    span = find_span(tok, prompt, rec.get("subject", ""))
    pos = pick_position(span, len(prompt), subject_token)
    base = View(prompt + [mask_id], pos, [(len(prompt), target)], tag="obj")

    views = []
    for pre, post in templates:
        pre_ids = encode(tok, pre) if pre else []
        post_ids = encode(tok, post) if post else []
        views.append(View(pre_ids + prompt + [mask_id] + post_ids, len(pre_ids) + pos,
                          [(len(pre_ids) + len(prompt), target)], tag="ctx"))
    if relation and span is not None:
        rel_pos = [i for i in range(len(prompt)) if not span[0] <= i < span[1]]
        variants = sample_masked_variants(prompt, rel_pos, mask_id, *relation, random.Random(seed))
        if len(variants) > 1 and not views:
            views.append(base)                       # identity view when no templates
        views += [View(v + [mask_id], pos, [(len(v), target)], tag="rel") for v in variants[1:]]
    return ViewSet(base, views or [base])


def reverse_views(tok, rec, mask_id, templates, relation=None, seed=0):
    """Reverse family: subject masked, new object appended, key at its first token."""
    prompt = encode(tok, rec["prompt"])
    span = find_span(tok, prompt, rec.get("subject", ""))
    obj = encode_target(tok, rec["target_new"])
    if span is None or not obj:
        return None
    rev = list(prompt)
    for i in range(*span):
        rev[i] = mask_id
    inject = len(rev)
    targets = [(i, prompt[i]) for i in range(*span)]
    base = View(rev + obj, inject, targets, tag="rev")

    views = []
    if relation:
        rel_pos = [i for i in range(len(prompt)) if not span[0] <= i < span[1]]
        variants = sample_masked_variants(rev, rel_pos, mask_id, *relation, random.Random(seed))
        views += [View(v + obj, inject, targets, tag="rev-rel") for v in variants]
    for pre, post in templates:
        pre_ids = encode(tok, pre) if pre else []
        post_ids = encode(tok, post) if post else []
        sh = len(pre_ids)
        views.append(View(pre_ids + rev + obj + post_ids, sh + inject,
                          [(sh + p, t) for p, t in targets], tag="rev-ctx"))
    return ViewSet(base, views or [base])


# ── QAEdit: in-place views of a declarative statement ──────────────────────

def statement_views(tok, statement, anchor, predict, mask_id, subject_token, templates,
                    relation=None, seed=0):
    """Mask the ``predict`` span inside the statement; key at the visible ``anchor`` span.

    Forward: anchor = subject, predict = object.  Reverse: the roles swap.
    """
    toks = encode(tok, statement)
    a = find_span_robust(tok, toks, anchor) if toks else None
    p = find_span_robust(tok, toks, predict) if toks else None
    if a is None or p is None:
        return None
    inject = pick_position(a, len(toks), subject_token)
    if p[0] <= inject < p[1]:                  # key must stay visible
        cand = [i for i in range(*a) if not p[0] <= i < p[1]]
        if not cand:
            return None
        inject = cand[0] if subject_token == "first" else cand[-1]
    base_ids = list(toks)
    for i in range(*p):
        base_ids[i] = mask_id
    targets = [(i, toks[i]) for i in range(*p)]
    base = View(base_ids, inject, targets, tag="stmt")

    glue = [i for i in range(len(toks)) if not a[0] <= i < a[1] and not p[0] <= i < p[1]]
    ratios, n = relation if relation else ((), 0)
    variants = sample_masked_variants(base_ids, glue, mask_id, ratios, n, random.Random(seed))
    views = [View(v, inject, targets, tag="stmt-rel") for v in variants]
    for pre, post in templates:
        if not pre and not post:
            continue                           # identity already present as the base
        pre_ids = encode(tok, pre) if pre else []
        post_ids = encode(tok, post) if post else []
        sh = len(pre_ids)
        views.append(View(pre_ids + base_ids + post_ids, sh + inject,
                          [(sh + q, t) for q, t in targets], tag="stmt-ctx"))
    return ViewSet(base, views)


def appended_mask_views(tok, question, anchor, target, mask_id, subject_token, templates):
    """Decoding-state views of Park & Jo (2026): question + [MASK]*N, key at the subject.

    Marked ``revealable`` so the value optimiser can reveal part of the target
    (partial-mask correction) at each step.
    """
    q = encode(tok, question or "")
    tgt = encode_target(tok, target)
    a = find_span_robust(tok, q, anchor) if q else None
    if not q or not tgt or a is None:
        return []
    pos = pick_position(a, len(q), subject_token)
    out = []
    for pre, post in templates:
        pre_ids = encode(tok, pre) if pre else []
        post_ids = encode(tok, post) if post else []
        start = len(pre_ids) + len(q)
        out.append(View(pre_ids + q + [mask_id] * len(tgt) + post_ids, len(pre_ids) + pos,
                        [(start + k, t) for k, t in enumerate(tgt)], revealable=True,
                        tag="append"))
    return out


def as_tensor(view, device):
    return torch.tensor([view.ids], device=device)
