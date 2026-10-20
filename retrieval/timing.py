"""Warm batch-one latency of the native readouts and BM25 (Table 5, time columns).

Timed boundary: raw query text and entity spans -> evidence card ids, i.e. tokenisation and
span alignment, the forward pass (stopped after the readout layer), normalisation, scoring
against the pre-encoded bank and budget allocation. Bank encoding, model loading and
evaluation are excluded. The released DiffRetriever / PromptReps encoders are timed with
their own code paths and are not covered here.

    python -m retrieval.timing --data data/retrieval/domains --enc runs/retrieval/domains \
        --results results/retrieval/domains --model dream
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from retrieval import metrics as M
from retrieval.common import POSITIONS, SEED_DOMAINS, readl, writej
from retrieval.encode import Wrapper, encode_batch, load, load_stage, readout_info
from retrieval.evaluate import BM25


def sample(records, per_group, seed=SEED_DOMAINS):
    out = []
    for d in sorted({r.get("domain") for r in records}, key=str):
        for layout in M.LAYOUTS:
            g = [r for r in records if r.get("domain") == d and r["layout"] == layout]
            g.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['input_id']}".encode()).digest())
            out += g[:per_group]
    return out


class Linker:
    def __init__(self, cards, entities):
        self.by_title = {e["subject"].casefold(): e["entity_id"] for e in entities}
        self.by_entity = {}
        for i, c in enumerate(cards):
            self.by_entity.setdefault(c["entity_id"], []).append(i)

    def __call__(self, r):
        return [self.by_entity[self.by_title[r["text"][slice(*t["subject_span"])].casefold()]]
                for t in r["targets"]]


def allocate(scores, n, protocol, pooled, cands):
    s = np.round(np.asarray(scores, dtype=np.float64), 6)
    if protocol == "entity":
        return [cands[j][int(np.argmax(s[j]))] for j in range(n)]
    if pooled:
        return np.argsort(-s[0], kind="stable")[:n].tolist()
    return M.merge_rankings([np.argsort(-x, kind="stable")[:n] for x in s[:n]], budget=n)


def native_engine(model, key, wrapper, cfg, bank, protocol, link):
    pos, pooled = POSITIONS.index(cfg["position"]), cfg["position"] == "prompt_mean"

    def search(r):
        info = readout_info(wrapper.tok, r)
        q = encode_batch(model, key, wrapper, [info], cfg["context"], "query", [cfg["layer"]])
        q = F.normalize(torch.as_tensor(q[f"L{cfg['layer']}"][0, :, pos], dtype=torch.float32,
                                        device=bank.device), dim=-1)
        n = len(r["targets"])
        if pooled:
            q = q[:1].expand(n, -1)
        cands = link(r) if protocol == "entity" else None
        if cands is None:
            scores = (q @ bank.T).cpu().numpy()
        else:
            scores = torch.einsum("sd,scd->sc", q[:n], bank[torch.tensor(cands, device=bank.device)]).cpu().numpy()
        return allocate(scores, n, protocol, pooled and cands is None, cands)
    return search


def bm25_engine(engine, protocol, link):
    def search(r):
        n = len(r["targets"])
        if protocol == "entity":
            cands = link(r)
            s = engine.scores([r["text"]], np.array(cands).reshape(-1))[0].reshape(n, 4)
            return allocate(s, n, protocol, False, cands)
        return allocate(engine.scores([r["text"]]), n, protocol, True, None)
    return search


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--enc", help="encodings (native methods)")
    ap.add_argument("--results", required=True, help="retrieval.evaluate output (selected settings)")
    ap.add_argument("--model", required=True, choices=["dream", "llada", "qwen", "bm25"])
    ap.add_argument("--per_group", type=int, default=20, help="queries per domain x layout")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=18)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    rows = readl(os.path.join(args.data, "inputs.jsonl"))
    cards = readl(os.path.join(args.data, "cards.jsonl"))
    link = Linker(cards, readl(os.path.join(args.data, "entities.jsonl")))
    queries = sample([r for r in rows if r["kind"] in ("single", "dual") and r["split"] == "test"],
                     args.per_group)
    engines = {}
    if args.model == "bm25":
        bm = BM25([c["text"] for c in cards])
        engines = {f"bm25.{p}": bm25_engine(bm, p, link) for p in ("global", "entity")}
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        model, tok = load(args.model, args.device)
        wrapper = Wrapper(tok, args.model)
        methods = ["qwen_pool"] if args.model == "qwen" else [f"{args.model}_{m}" for m in ("l0", "deep", "pool")]
        bids = ["bank:" + c["card_id"] for c in cards]
        for m in methods:
            for p in ("global", "entity"):
                cfg = json.load(open(os.path.join(args.results, p, m + ".json")))["params"]
                b = load_stage(os.path.join(args.enc, args.model, f"{cfg['context']}_passage"),
                               cfg["layer"], bids)[:, 0, POSITIONS.index(cfg["position"])]
                bank = F.normalize(torch.as_tensor(b, dtype=torch.float32, device=args.device), dim=-1)
                engines[f"{m}.{p}"] = native_engine(model, args.model, wrapper, cfg, bank, p, link)

    sync = torch.cuda.synchronize if args.model != "bm25" else (lambda: None)
    rng = np.random.default_rng(SEED_DOMAINS)
    times = {k: [] for k in engines}
    with torch.inference_mode():
        for _ in range(args.repeats):
            for k in rng.permutation(list(engines)):
                search = engines[k]
                for j in range(args.warmup):
                    search(queries[(j * 17) % len(queries)])
                for i in rng.permutation(len(queries)):
                    sync()
                    t0 = time.perf_counter_ns()
                    search(queries[int(i)])
                    sync()
                    times[k].append((time.perf_counter_ns() - t0) / 1e6)
    summary = {k: dict(median_ms=float(np.median(v)), n=len(v)) for k, v in times.items()}
    for k, v in summary.items():
        print(f"  {k:<24s} {v['median_ms']:8.2f} ms/query")
    writej(os.path.join(args.results, f"timing_{args.model}.json"), summary)


if __name__ == "__main__":
    main()
