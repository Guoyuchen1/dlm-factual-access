"""Released DiffRetriever (Dream / LLaDA, 4 query / 16 passage representative tokens, one
denoising step) and PromptReps (Qwen2.5-7B-Instruct, 20 / 20) encodings.

The encoders are used unmodified from the upstream repository, cloned at the pinned
commit (see retrieval.common.UPSTREAM)::

    git clone https://github.com/ielab/diffretriever && git -C diffretriever checkout 1689527a
    python -m retrieval.baselines --diffretriever diffretriever --data data/retrieval/domains \
        --model dream --out runs/retrieval/domains

Writes ``<out>/<model>/official_{query,passage}/*.npz`` with ``repr_hidden``,
``sparse_indices`` and ``sparse_values``; score them with ``retrieval.evaluate official``.
"""

import argparse
import importlib
import os
import sys
import types

import numpy as np
import torch
from tqdm import tqdm

from retrieval.common import MODELS, readl, writej

K = {"dream": (4, 16), "llada": (4, 16), "qwen": (20, 20)}


def load_adapter(repo, key):
    pkg = types.ModuleType("released_models")          # bypass the training-only package __init__
    pkg.__path__ = [os.path.join(repo, "src", "models")]
    sys.modules["released_models"] = pkg
    path, rev = MODELS[key]
    from huggingface_hub import snapshot_download
    local = snapshot_download(path, revision=rev)
    prompts = {r: os.path.join(repo, "prompts", "default", f"{r}_prompt_few.yaml") for r in ("query", "passage")}
    kw = dict(model_name=local, max_length=512, normalize=True, query_prompt=prompts["query"],
              passage_prompt=prompts["passage"], attn_implementation="sdpa")
    if key == "dream":
        cls = importlib.import_module("released_models.diffretriever_dream").DreamRetriever
        adapter = cls(**kw, n_gen_tokens=4, num_denoise_steps=1)
    elif key == "llada":
        cls = importlib.import_module("released_models.diffretriever_llada").LLaDA2Retriever
        adapter = cls(**kw, n_gen_tokens=4, num_denoise_steps=1, mask_token_id=126336)
    else:
        cls = importlib.import_module("released_models.promptreps").PromptRepsRetriever
        adapter = cls(**kw, num_pooled_tokens=20)
    for role in ("query", "passage"):                     # few-word prompts for both roles
        spec = adapter._load_yaml_prompt(prompts[role])
        pre, suf = adapter._build_chat_prompt_ids(spec)
        setattr(adapter, f"_{role}_prefix_ids", pre)
        setattr(adapter, f"_{role}_suffix_ids", suf)
    return adapter.eval()


@torch.no_grad()
def encode(adapter, key, texts, query):
    k = K[key][0 if query else 1]
    if key == "dream":
        adapter.n_gen_tokens = k
        out = adapter.encode(texts, batch_size=len(texts), encoding_mode="promptreps", is_query=query,
                             show_progress=False, encode_type="all_steps")
    elif key == "llada":
        adapter.n_gen_tokens = k
        enc = adapter._tokenize_promptreps(texts, query)
        dev = next(adapter.backbone.parameters()).device
        content = importlib.import_module("released_models.sparse_utils").get_content_token_ids(
            texts, adapter.tokenizer)
        out = adapter.forward(**{n: v.to(dev) for n, v in enc.items()}, encoding_mode="promptreps",
                              encode_type="all_steps", is_query=query, content_token_ids=content)
    else:
        adapter.num_pooled_tokens = k
        out = adapter.encode(texts, batch_size=len(texts), is_query=query, encode_type="all_steps",
                             strict=True)
    return {n: out[n].float().cpu().numpy().astype(np.int32 if n == "sparse_indices" else np.float16)
            for n in ("repr_hidden", "sparse_indices", "sparse_values")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--diffretriever", required=True, help="clone of the upstream repository")
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True, choices=list(K))
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    adapter = load_adapter(args.diffretriever, args.model)      # upstream uses device_map="auto"
    rows = readl(os.path.join(args.data, "inputs.jsonl"))
    for role, recs in (("passage", [r for r in rows if r["kind"] == "bank"]),
                       ("query", [r for r in rows if r["kind"] != "bank"])):
        stage = os.path.join(args.out, args.model, f"official_{role}")
        os.makedirs(stage, exist_ok=True)
        recs = sorted(recs, key=lambda r: (len(r["text"]), r["input_id"]))
        for i in tqdm(range(0, len(recs), args.batch), desc=f"{args.model} official {role}"):
            path = os.path.join(stage, f"{i:06d}.npz")
            if not os.path.exists(path):
                chunk = recs[i:i + args.batch]
                arrays = encode(adapter, args.model, [r["text"] for r in chunk], role == "query")
                np.savez(path, ids=np.array([r["input_id"] for r in chunk]), **arrays)
        writej(os.path.join(stage, "complete.json"), dict(n=len(recs), k=K[args.model]))


if __name__ == "__main__":
    main()
