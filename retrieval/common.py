"""Shared constants and I/O for the retrieval experiments (paper §4, App. F)."""

import json
import os
from pathlib import Path

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"     # scoring device

# Instruct checkpoints used for retrieval (pinned revisions of the paper runs).
MODELS = {
    "dream": ("Dream-org/Dream-v0-Instruct-7B", "05334cb9faaf763692dcf9d8737c642be2b2a6ae"),
    "llada": ("GSAI-ML/LLaDA-8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07"),
    "qwen": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
}
# Readout layers: -1 = input embedding, 0..N-1 = block outputs, N = final norm.
LAYER_GRID = {
    "dream": [-1, 0, 2, 5, 7, 14, 21, 27, 28],
    "qwen": [-1, 0, 2, 5, 7, 14, 21, 27, 28],
    "llada": [-1, 0, 2, 5, 7, 16, 24, 31, 32],
}
POSITIONS = ["subject_mean", "subject_last", "prompt_mean"]
# [MASK] slots appended in the "few" context for (query, passage); Qwen is autoregressive.
N_MASKS = {"dream": (4, 16), "llada": (4, 16), "qwen": (0, 0)}

# The released few-word retrieval prompt of DiffRetriever / PromptReps.
FEW_PROMPT = {
    role: dict(system="You are an AI assistant that can understand human language.",
               user_prefix=f'{name}: "',
               user_suffix=f'". Use a few words to represent the {name.lower()} in a retrieval '
                           f'task. Make sure your words are in lowercase.',
               assistant_prefix='The words are: "')
    for role, name in (("query", "Query"), ("passage", "Passage"))
}

SEED_FILM = 20260910        # film-only benchmark (F.3), global bootstrap
SEED_STATS = 20260911       # entity-protocol bootstrap and causal inference
SEED_DOMAINS = 20260915     # five-domain benchmark and natural RAG
UPSTREAM = "https://github.com/ielab/diffretriever @ 1689527a24497f449cfbc3f4713238b8e6e7a4ad"


def readl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def writel(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def writej(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def readj(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
