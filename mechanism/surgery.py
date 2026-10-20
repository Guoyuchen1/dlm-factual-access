"""Layer-0 attention surgery (paper §2.3, Table 1).

The clean input is run with the subject rows of the layer-0 attention restricted
to one class of edges (an additive -inf mask applied before the softmax, so the
kept edges are renormalised). The resulting layer-0 attention output is spliced
into the corrupted run at the subject positions only, giving an IE comparable to
restoring the full layer-0 attention output (mode ``none``).
"""

import contextlib

import torch

from mechanism.tracing import prob

MODES = ["none", "sink_off", "subj_to_relation", "subj_internal_only", "self_only",
         "subj_to_mask_only"]


def edge_mask(mode, length, subject, relation_end, mask_pos, offset=0):
    """Additive [L, L] mask in hook coordinates (0 = keep, -inf = cut).

    ``subj_to_relation`` keeps subject -> {subject ∪ relation template}; the relation
    template is [subject end, first [MASK]). ``self_only`` restricts every row.
    """
    s0, s1 = subject[0] + offset, subject[1] + offset
    rel_end, mpos = relation_end + offset, mask_pos + offset
    am = torch.zeros(length, length)
    neg = float("-inf")
    rows = range(s0, s1)
    if mode == "sink_off":
        am[:, 0] = neg
    elif mode == "self_only":
        am.fill_(neg)
        am.fill_diagonal_(0.0)
    elif mode in ("subj_internal_only", "subj_to_relation", "subj_to_mask_only"):
        for p in rows:
            am[p, :] = neg
            if mode == "subj_to_mask_only":
                am[p, mpos] = 0.0
                continue
            am[p, s0:s1] = 0.0
            if mode == "subj_to_relation":
                am[p, s1:rel_end] = 0.0
    elif mode != "none":
        raise ValueError(mode)
    return am


@contextlib.contextmanager
def sdpa_mask(dlm, layer, mask):
    """Add ``mask`` to the attention logits of one layer (flash-attention disabled)."""
    import torch.nn.functional as tnf
    original = tnf.scaled_dot_product_attention
    state = {"on": False}

    def patched(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
        if state["on"]:
            m = mask.to(q.dtype).to(q.device)[None, None]
            attn_mask = m if attn_mask is None else attn_mask + m
            is_causal = False
        return original(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                        is_causal=is_causal, scale=scale, **kw)

    blk = dlm.block(layer)
    hooks = [blk.register_forward_pre_hook(lambda *a: state.update(on=True)),
             blk.register_forward_hook(lambda *a: state.update(on=False))]
    saved = {i: b.flash_attn_func for i, b in enumerate(dlm.layers) if hasattr(b, "flash_attn_func")}
    for i in saved:
        dlm.layers[i].flash_attn_func = None
    tnf.scaled_dot_product_attention = patched
    try:
        yield
    finally:
        tnf.scaled_dot_product_attention = original
        for i, fn in saved.items():
            dlm.layers[i].flash_attn_func = fn
        for h in hooks:
            h.remove()


@torch.no_grad()
def _attn_out(dlm, layer, ids):
    cap = {}
    h = dlm.attn_out(layer).register_forward_hook(lambda m, i, o: cap.update(t=o.detach().clone()))
    try:
        dlm.logits(ids)
    finally:
        h.remove()
    return cap["t"]


@torch.no_grad()
def surgery_ie(dlm, ex, mode, layer=0):
    """IE of the surgically restricted clean layer-0 attention, restored at the subject."""
    length = len(ex.clean) + dlm.offset
    mask = edge_mask(mode, length, ex.spans["subject"], ex.spans["relation"][1],
                     ex.readout, dlm.offset)
    with sdpa_mask(dlm, layer, mask):
        clean = _attn_out(dlm, layer, ex.clean)
    patched = _attn_out(dlm, layer, ex.corrupt)
    pos = [p + dlm.offset for p in range(*ex.spans["subject"])]
    patched[0, pos] = clean[0, pos]
    h = dlm.attn_out(layer).register_forward_hook(lambda m, i, o: patched)
    try:
        p = prob(dlm, ex.corrupt, ex.readout, ex.target_id)
    finally:
        h.remove()
    return (p - ex.p_corr) / ex.effect
