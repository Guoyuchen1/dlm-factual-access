"""Second moment of MLP keys under the DLM masking distribution (paper App. C.1).

    C_l = E_x E_{r~U(lo,hi)} E_{x~q_r(.|x)} [ k_l k_l^T | position not masked ]

Keys are the inputs of the layer-l MLP down-projection. Each text chunk is
corrupted ``n_views`` times with an independent mask ratio r ~ U(lo, hi); keys
are collected only at visible (unmasked, non-pad) positions. ``--clean`` gives
the clean-text statistics used in the whitening ablation (App. D.4).

Usage:
    python -m util.covariance --model llada --layers 5 6 7 \
        --text_path wiki.jsonl --out_dir covariance_cache
"""

import argparse
import json
import os

import numpy as np
import torch
from tqdm import tqdm

from util.models import load_dlm, model_slug


def cov_path(cov_dir, model_path, layer):
    return os.path.join(cov_dir, f"{model_slug(model_path)}_layer{layer}_key_cov.pt")


def load_covariance(cov_dir, model_path, layers):
    """{layer: C (float32, CPU) or None}. Missing files fall back to plain ROME (k / k^T k)."""
    out = {}
    for layer in layers:
        path = cov_path(cov_dir, model_path, layer) if cov_dir else None
        if path and os.path.exists(path):
            out[layer] = torch.load(path, map_location="cpu")["C"].float()
            print(f"[cov] layer {layer}: {path}")
        else:
            out[layer] = None
            if cov_dir:
                print(f"[cov] layer {layer}: not found ({path}); no whitening")
    return out


# ── text corpus ────────────────────────────────────────────────────────────

def load_texts(text_path, n_samples, max_words=256, seed=42):
    """One random ``max_words`` window per article.

    ``text_path``: a JSONL file with a ``text`` field (e.g. WikiExtractor output),
    a plain-text file (one article per line) or a directory of such files.
    Empty → WikiText-103 (train) from the HF hub.
    """
    rng = np.random.RandomState(seed)
    buffer_size = min(n_samples * 3, 500000)
    buf = []
    if text_path:
        files = [text_path]
        if os.path.isdir(text_path):
            files = sorted(os.path.join(r, n) for r, _, ns in os.walk(text_path) for n in ns)
        for fp in files:
            with open(fp, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("{"):
                        try:
                            line = json.loads(line).get("text", "")
                        except json.JSONDecodeError:
                            continue
                    if len(line) > 100:
                        buf.append(line)
                    if len(buf) >= buffer_size:
                        break
            if len(buf) >= buffer_size:
                break
    else:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                          split="train", streaming=True)
        for row in ds:
            if len(row["text"]) > 100:
                buf.append(row["text"].strip())
            if len(buf) >= buffer_size:
                break
    rng.shuffle(buf)
    texts = []
    for text in buf[:n_samples]:
        words = text.split()
        if len(words) > max_words:
            st = rng.randint(0, len(words) - max_words)
            text = " ".join(words[st:st + max_words])
        texts.append(text)
    if len(texts) < n_samples:
        print(f"[cov] requested {n_samples} chunks, got {len(texts)}")
    return texts


# ── estimation ─────────────────────────────────────────────────────────────

def random_mask(attn, mask_id, ids, rng, gen, low, high):
    """Mask ceil(r * n_valid) random visible positions per row, r ~ U(low, high)."""
    masked = torch.zeros_like(ids, dtype=torch.bool)
    for b in range(ids.shape[0]):
        valid = torch.nonzero(attn[b].bool(), as_tuple=False).flatten()
        n_valid = len(valid)
        if n_valid == 0:
            continue
        n_mask = min(n_valid, max(1, int(np.ceil(rng.uniform(low, high) * n_valid))))
        perm = torch.randperm(n_valid, generator=gen)[:n_mask].to(valid.device)
        masked[b, valid[perm]] = True
    return torch.where(masked, torch.full_like(ids, mask_id), ids), masked


@torch.no_grad()
def estimate(dlm, layer, texts, batch_size=32, max_len=256, n_views=2,
             low=0.15, high=0.75, clean=False, seed=1234):
    tok = dlm.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    rng = np.random.RandomState(seed + layer)
    gen = torch.Generator().manual_seed(seed + layer)
    C, n_keys = None, 0
    for st in tqdm(range(0, len(texts), batch_size), desc=f"cov layer {layer}"):
        enc = tok(texts[st:st + batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len, add_special_tokens=False)
        ids = enc["input_ids"].to(dlm.device)
        attn = enc["attention_mask"].to(dlm.device)
        for _ in range(1 if clean else n_views):
            if clean:
                x, masked = ids, torch.zeros_like(ids, dtype=torch.bool)
            else:
                x, masked = random_mask(attn, dlm.mask_id, ids, rng, gen, low, high)
            keys = dlm.mlp_io(layer, x, which="in")[:, dlm.offset:]   # drop Dream's BOS column
            keep = attn.bool() & ~masked
            k = keys[keep].double()
            C = k.T @ k if C is None else C + k.T @ k     # float64 accumulation on device
            n_keys += k.shape[0]
    return (C / max(n_keys, 1)).float().cpu(), n_keys


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="llada")
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--text_path", default="", help="JSONL/TXT corpus; empty = WikiText-103")
    ap.add_argument("--out_dir", default="covariance_cache")
    ap.add_argument("--n_samples", type=int, default=100000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--n_views", type=int, default=2)
    ap.add_argument("--mask_low", type=float, default=0.15)
    ap.add_argument("--mask_high", type=float, default=0.75)
    ap.add_argument("--clean", action="store_true", help="no masking (clean-text covariance)")
    ap.add_argument("--reg", type=float, default=1e-5, help="Tikhonov term stored in C_inv")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dlm = load_dlm(args.model, args.device)
    texts = load_texts(args.text_path, args.n_samples, args.max_len)
    os.makedirs(args.out_dir, exist_ok=True)
    for layer in args.layers:
        path = cov_path(args.out_dir, dlm.model_path, layer)
        if os.path.exists(path):
            print(f"[cov] exists, skip: {path}")
            continue
        C, n_keys = estimate(dlm, layer, texts, args.batch_size, args.max_len, args.n_views,
                             args.mask_low, args.mask_high, args.clean, args.seed)
        eye = torch.eye(C.shape[0], dtype=torch.float64)
        C_inv = torch.linalg.inv(C.double() + args.reg * eye).float()
        torch.save({"C": C, "C_inv": C_inv, "n_keys": n_keys, "reg_factor": args.reg,
                    "model_name": dlm.model_path, "layer_idx": layer, "arch": dlm.arch,
                    "mask_token_id": dlm.mask_id, "n_views_per_sentence": args.n_views,
                    "mask_ratio_low": args.mask_low, "mask_ratio_high": args.mask_high,
                    "variant": "clean" if args.clean else "maskavg"}, path)
        print(f"[cov] layer {layer}: {n_keys:,} keys -> {path}")


if __name__ == "__main__":
    main()
