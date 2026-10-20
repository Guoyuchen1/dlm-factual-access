"""Per-entity access-state readouts (paper §4.1, eq. 11).

For every input and every entity span we store, at a grid of layers, the hidden
state pooled over the span (``subject_mean``), at its last token
(``subject_last``) and over the whole text (``prompt_mean``, the whole-query
pooling baseline). Two contexts:

    clean  the raw text
    few    the released few-word retrieval prompt: chat(prefix + text + suffix)
           followed, for the DLMs, by K [MASK] slots and a 3-token tail
           (K = 4 for queries, 16 for passages); one forward pass

    python -m retrieval.encode --data data/retrieval/domains --model dream \
        --out runs/retrieval/domains
"""

import argparse
import os

import numpy as np
import torch
from tqdm import tqdm

from retrieval.common import FEW_PROMPT, LAYER_GRID, MODELS, N_MASKS, POSITIONS, readl, writej

SENTINEL = "XSENTINELX"


class _Stop(Exception):
    pass


def load(key, device="cuda:0"):
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    path, rev = MODELS[key]
    tok = AutoTokenizer.from_pretrained(path, revision=rev, trust_remote_code=True)
    tok.padding_side = "left"
    kw = dict(revision=rev, trust_remote_code=True, torch_dtype=torch.bfloat16)
    if key == "qwen":
        model = AutoModelForCausalLM.from_pretrained(path, attn_implementation="sdpa", **kw)
    elif key == "dream":
        model = AutoModel.from_pretrained(path, attn_implementation="sdpa", **kw)
    else:
        model = AutoModel.from_pretrained(path, **kw)
    return model.to(device).eval(), tok


def parts(model, key):
    """(embedding, blocks, final norm) of each backbone."""
    if key == "llada":
        t = model.model.transformer
        return t.wte, list(t.blocks), t.ln_f
    m = model.model
    return m.embed_tokens, list(m.layers), m.norm


def mask_id(tok, key):
    mid = getattr(tok, "mask_token_id", None)
    return 126336 if mid is None and key == "llada" else mid


# ── alignment of character spans to tokens ─────────────────────────────────

def char_to_tokens(tok, text):
    """(ids, offsets, offsets_are_bytes)."""
    if tok.is_fast:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], enc["offset_mapping"], False
    ids = tok.encode(text, add_special_tokens=False)
    pieces = [t.encode("utf-8") if t in tok.all_special_tokens
              else bytes(tok.byte_decoder[c] for c in t) for t in tok.convert_ids_to_tokens(ids)]
    assert b"".join(pieces) == text.encode("utf-8")
    offsets, cur = [], 0
    for p in pieces:
        offsets.append((cur, cur + len(p)))
        cur += len(p)
    return ids, offsets, True


def span_tokens(text, offsets, is_bytes, span):
    a, b = span
    if is_bytes:
        a, b = len(text[:a].encode("utf-8")), len(text[:b].encode("utf-8"))
    ix = [i for i, (x, y) in enumerate(offsets) if y > a and x < b and y > x]
    assert ix and offsets[ix[0]][0] <= a and offsets[ix[-1]][1] >= b, (text, span)
    return ix


def readout_info(tok, rec):
    """Token ids and, per entity target, the [subject_mean, subject_last, prompt_mean] indices."""
    ids, offsets, is_bytes = char_to_tokens(tok, rec["text"])
    pos = []
    for t in rec["targets"]:
        s = span_tokens(rec["text"], offsets, is_bytes, t["subject_span"])
        pos.append([s, s[-1:], list(range(len(ids)))])
    return {"ids": ids, "positions": pos}


# ── prompt construction ────────────────────────────────────────────────────

def chat_affixes(tok, spec):
    """Split the chat-templated prompt at the text slot: (prefix ids, suffix ids)."""
    msgs = [{"role": "system", "content": spec["system"]},
            {"role": "user", "content": spec["user_prefix"] + SENTINEL + spec["user_suffix"]}]
    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pre, post = full.split(SENTINEL, 1)
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    return enc(pre), enc(post + spec["assistant_prefix"])


def tail_ids(tok, key, n=3):
    """Closing quote, end-of-turn token, then EOS padding (absorbs structural tokens)."""
    out = []
    q = tok.encode('"', add_special_tokens=False)
    if len(q) == 1:
        out.append(q[0])
    turn = tok.convert_tokens_to_ids("<|eot_id|>" if key == "llada" else "<|im_end|>")
    if key == "llada" and (turn is None or turn == tok.unk_token_id):
        turn = 126348
    if turn is not None and turn != tok.unk_token_id and turn != tok.eos_token_id:
        out.append(turn)
    while len(out) < n:
        out.append(tok.eos_token_id)
    return out[:n]


class Wrapper:
    """Builds clean / few input sequences and records where the text starts."""

    def __init__(self, tok, key):
        self.tok, self.key = tok, key
        self.affix = {role: chat_affixes(tok, FEW_PROMPT[role]) for role in FEW_PROMPT}
        self.tail = tail_ids(tok, key)
        self.mask = mask_id(tok, key)

    def sequence(self, ids, context, role):
        """(token ids, offset of the text inside them)."""
        if context == "clean":
            return list(ids), 0
        pre, suf = self.affix[role]
        k = N_MASKS[self.key][0 if role == "query" else 1]
        extra = [self.mask] * k + self.tail if k else []
        return pre + list(ids) + suf + extra, len(pre)


def batch_inputs(wrapper, infos, context, role, device, dtype):
    seqs = [wrapper.sequence(x["ids"], context, role) for x in infos]
    L = max(len(s) for s, _ in seqs)
    pad = wrapper.tok.pad_token_id if wrapper.tok.pad_token_id is not None else wrapper.tok.eos_token_id
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    attn = torch.zeros((len(seqs), L), dtype=torch.long)
    starts = []
    for b, (s, off) in enumerate(seqs):
        ids[b, L - len(s):] = torch.tensor(s)
        attn[b, L - len(s):] = 1
        starts.append(L - len(s) + off)
    ids, attn = ids.to(device), attn.to(device)
    if wrapper.key == "dream":            # bidirectional mask that hides padding only
        m = torch.zeros(len(seqs), 1, L, L, dtype=dtype, device=device)
        padm = ~attn.bool()
        m = m.masked_fill(padm[:, None, None, :], torch.finfo(dtype).min)
        attn = m.masked_fill(padm[:, None, :, None], torch.finfo(dtype).min)
    return ids, attn, starts


def forward(model, key, ids, attn):
    if key == "llada":
        return model(input_ids=ids, attention_mask=attn)
    return model.model(input_ids=ids, attention_mask=attn, use_cache=False)


@torch.no_grad()
def encode_batch(model, key, wrapper, infos, context, role, layers, slots=2):
    """{f"L{layer}": [B, slots, len(POSITIONS), d] float16} for one batch."""
    emb, blocks, norm = parts(model, key)
    device, dtype = emb.weight.device, emb.weight.dtype
    ids, attn, starts = batch_inputs(wrapper, infos, context, role, device, dtype)
    w = torch.zeros(len(infos), slots, len(POSITIONS), ids.shape[1], device=device)
    for b, (x, st) in enumerate(zip(infos, starts)):
        for s, pp in enumerate(x["positions"][:slots]):
            for p, ix in enumerate(pp):
                w[b, s, p, [i + st for i in ix]] = 1
    counts = w.sum(-1, keepdim=True).clamp(min=1)
    buf, n = {}, len(blocks)
    last = max(layers)

    def hook(layer):
        def fn(mod, inp, out):
            if layer in buf:
                return
            h = out[0] if isinstance(out, tuple) else out
            buf[layer] = (torch.einsum("bspt,btd->bspd", w, h.float()) / counts).half().cpu().numpy()
            if layer == last and last < n:
                raise _Stop
        return fn

    hs = [emb.register_forward_hook(hook(-1))] if -1 in layers else []
    hs += [blocks[l].register_forward_hook(hook(l)) for l in layers if 0 <= l < n]
    if n in layers:
        hs.append(norm.register_forward_hook(hook(n)))
    try:
        forward(model, key, ids, attn)
    except _Stop:
        pass
    finally:
        for h in hs:
            h.remove()
    return {f"L{l}": buf[l] for l in layers}


def load_stage(stage_dir, layer, ids):
    """Features of ``ids`` at one layer: [len(ids), slots, len(POSITIONS), d]."""
    out, index = None, {x: i for i, x in enumerate(ids)}
    for name in sorted(os.listdir(stage_dir)):
        if not name.endswith(".npz"):
            continue
        with np.load(os.path.join(stage_dir, name)) as z:
            arr = z[f"L{layer}"]
            if out is None:
                out = np.zeros((len(ids),) + arr.shape[1:], np.float16)
            rows = [(index[x], j) for j, x in enumerate(z["ids"].tolist()) if x in index]
            if rows:
                dst, src = zip(*rows)
                out[list(dst)] = arr[list(src)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="benchmark directory with inputs.jsonl")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--contexts", nargs="+", default=["clean", "few"])
    ap.add_argument("--layers", type=int, nargs="+", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    layers = args.layers or LAYER_GRID[args.model]
    model, tok = load(args.model, args.device)
    wrapper = Wrapper(tok, args.model)
    rows = readl(os.path.join(args.data, "inputs.jsonl"))
    groups = {"passage": [r for r in rows if r["kind"] == "bank"],
              "query": [r for r in rows if r["kind"] != "bank"]}
    info = {r["input_id"]: readout_info(tok, r) for r in rows}
    for context in args.contexts:
        for role, recs in groups.items():
            stage = os.path.join(args.out, args.model, f"{context}_{role}")
            if os.path.exists(os.path.join(stage, "complete.json")):
                continue
            os.makedirs(stage, exist_ok=True)
            recs = sorted(recs, key=lambda r: (len(info[r["input_id"]]["ids"]), r["input_id"]))
            for i in tqdm(range(0, len(recs), args.batch), desc=f"{args.model} {context} {role}"):
                path = os.path.join(stage, f"{i:06d}.npz")
                if os.path.exists(path):
                    continue
                chunk = recs[i:i + args.batch]
                feats = encode_batch(model, args.model, wrapper, [info[r["input_id"]] for r in chunk],
                                     context, role, layers, slots=2 if role == "query" else 1)
                np.savez(path, ids=np.array([r["input_id"] for r in chunk]), **feats)
            writej(os.path.join(stage, "complete.json"),
                   dict(n=len(recs), layers=layers, positions=POSITIONS, model=MODELS[args.model]))


if __name__ == "__main__":
    main()
