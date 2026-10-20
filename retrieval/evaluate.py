"""Card-retrieval evaluation (paper §4.2, Table 5; App. F.1).

Two protocols over the same queries:
  global  every entity readout ranks the full card bank; rankings are merged
          round-robin into the shared budget (pooling methods return one ranking)
  entity  the same exact-title linker gives every method the four cards of each
          query entity; the budget gives one card per entity

Readout selection is done on validation only (objective = mean of single R@1,
adjacent All@2, crossed All@2), separately per protocol, before test scoring:
  <model>_l0    fixed: clean input, last subject token, output of block 0
  <model>_deep  best subject readout over {clean, few} x {mean, last} x layers
  <model>_pool  best whole-query mean over {clean, few} x layers

    python -m retrieval.evaluate native --data data/retrieval/domains \
        --enc runs/retrieval/domains --model dream --out results/retrieval/domains
    python -m retrieval.evaluate bm25   --data data/retrieval/domains --out results/retrieval/domains
    python -m retrieval.evaluate table  --out results/retrieval/domains
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F

from retrieval import metrics as M
from retrieval.common import DEVICE, LAYER_GRID, POSITIONS, SEED_STATS, readl, writej
from retrieval.encode import load_stage


def bundle(data_dir):
    """Queries, cards, per-entity candidate cards (title linker) and the card index."""
    rows = readl(os.path.join(data_dir, "inputs.jsonl"))
    cards = readl(os.path.join(data_dir, "cards.jsonl"))
    entities = readl(os.path.join(data_dir, "entities.jsonl"))
    records = [r for r in rows if r["kind"] in ("single", "dual")]
    by_title = {e["subject"].casefold(): e["entity_id"] for e in entities}
    by_entity = {}
    for i, c in enumerate(cards):
        by_entity.setdefault(c["entity_id"], []).append(i)
    candidates = [[by_entity[by_title[t["subject"].casefold()]] for t in r["targets"]]
                  for r in records]
    return records, cards, candidates, {c["card_id"]: i for i, c in enumerate(cards)}


def summarize(values, records, protocol, bootstrap=True):
    if protocol == "global":
        return M.summarize(values, records, 1000 if bootstrap else 0)
    return M.summarize(values, records, 2000 if bootstrap else 0, seed=SEED_STATS)


def by_domain(values, records, protocol):
    domains = sorted({r.get("domain") for r in records} - {None})
    return {d: summarize(values[[i for i, r in enumerate(records) if r["domain"] == d]],
                         [r for r in records if r["domain"] == d], protocol) for d in domains}


def _normalize(x):
    return F.normalize(torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEVICE), dim=-1)


def global_values(q, b, records, ci, pooled):
    """q: [N, 2, d] query readouts; b: [M, d] card readouts."""
    bank = _normalize(b)
    out = np.empty((len(records), len(M.NAMES)))
    for st in range(0, len(q), 128):
        scores = (_normalize(q[st:st + 128]) @ bank.T).cpu().numpy()
        for j, s in enumerate(scores):
            r = records[st + j]
            gold = [ci[g] for g in r["gold"]]
            out[st + j] = (M.expected_metrics(s[0], gold) if pooled
                           else M.balanced_metrics(s[:len(gold)], gold, r["input_id"]))
    return out


def entity_values(q, b, records, candidates, ci, pooled):
    b = b.astype(np.float32)
    b /= np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    q = q.astype(np.float32).copy()
    if pooled:
        q[:, 1] = q[:, 0]                        # one query vector for both entities
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    out = []
    for i, (r, cc) in enumerate(zip(records, candidates)):
        local = [b[c] @ q[i, j] for j, c in enumerate(cc)]
        gold = [c.index(ci[g]) for c, g in zip(cc, r["gold"])]
        out.append(M.entity_balanced(local, gold))
    return np.asarray(out)


def values_for(protocol, q, b, records, candidates, ci, pooled):
    if protocol == "global":
        return global_values(q, b, records, ci, pooled)
    return entity_values(q, b, records, candidates, ci, pooled)


def save(out_dir, method, protocol, params, val, values, records):
    test = summarize(values, records, protocol)
    os.makedirs(os.path.join(out_dir, protocol), exist_ok=True)
    np.savez(os.path.join(out_dir, protocol, method + ".npz"), metrics=values, names=np.array(M.NAMES),
             ids=np.array([r["input_id"] for r in records]))
    writej(os.path.join(out_dir, protocol, method + ".json"),
           dict(method=method, protocol=protocol, params=params, val_objective=val, test=test,
                by_domain=by_domain(values, records, protocol)))
    print(f"  {protocol:<6s} {method:<22s} " + "  ".join(f"{x:6.2f}" for x in M.headline(test)))


# ── native readouts ─────────────────────────────────────────────────────────

def native(args):
    records, cards, candidates, ci = bundle(args.data)
    layers = args.layers or LAYER_GRID[args.model]
    split = {s: [i for i, r in enumerate(records) if r["split"] == s] for s in ("val", "test")}
    stage = lambda ctx, role: os.path.join(args.enc, args.model, f"{ctx}_{role}")
    qids, bids = [r["input_id"] for r in records], ["bank:" + c["card_id"] for c in cards]
    allowed = ["prompt_mean"] if args.model == "qwen" else POSITIONS

    options = {"global": [], "entity": []}
    for ctx in args.contexts:
        for layer in layers:
            q = load_stage(stage(ctx, "query"), layer, qids)[split["val"]]
            b = load_stage(stage(ctx, "passage"), layer, bids)[:, 0]
            vr, vc = [records[i] for i in split["val"]], [candidates[i] for i in split["val"]]
            for pos in allowed:
                p = POSITIONS.index(pos)
                for protocol in options:
                    v = values_for(protocol, q[:, :, p], b[:, p], vr, vc, ci, pos == "prompt_mean")
                    options[protocol].append(dict(context=ctx, layer=layer, position=pos,
                                                  val=M.objective(summarize(v, vr, protocol, False))))
            print(f"[val] {args.model} {ctx} layer {layer} done")

    def best(rows):
        return max(rows, key=lambda o: (o["val"], -layers.index(o["layer"]), o["context"] == "clean",
                                        o["position"] == "subject_last"))

    chosen = {}
    for protocol, rows in options.items():
        if args.model == "qwen":
            chosen[protocol] = {"qwen_pool": best(rows)}
            continue
        subj = [o for o in rows if o["position"] != "prompt_mean"]
        chosen[protocol] = {
            f"{args.model}_l0": next(o for o in subj if o["context"] == "clean" and o["layer"] == 0
                                     and o["position"] == "subject_last"),
            f"{args.model}_deep": best(subj),
            f"{args.model}_pool": best([o for o in rows if o["position"] == "prompt_mean"])}
    writej(os.path.join(args.out, f"{args.model}_selection.json"), dict(selected=chosen, options=options))

    tr, tc = [records[i] for i in split["test"]], [candidates[i] for i in split["test"]]
    for protocol, methods in chosen.items():
        for method, o in methods.items():
            q = load_stage(stage(o["context"], "query"), o["layer"], qids)[split["test"]]
            b = load_stage(stage(o["context"], "passage"), o["layer"], bids)[:, 0]
            p = POSITIONS.index(o["position"])
            v = values_for(protocol, q[:, :, p], b[:, p], tr, tc, ci, o["position"] == "prompt_mean")
            save(args.out, method, protocol, o, o["val"], v, tr)


# ── BM25 ────────────────────────────────────────────────────────────────────

class BM25:
    """Porter-stemmed BM25 (k1 = 1.2, b = 0.75) with binary query term weights."""

    def __init__(self, texts):
        from nltk.stem import PorterStemmer
        from sklearn.feature_extraction.text import CountVectorizer
        stem = PorterStemmer()
        self.vec = CountVectorizer(analyzer=lambda t: [stem.stem(w) for w in re.findall(r"\b\w+\b", t.lower())])
        counts = self.vec.fit_transform(texts).astype(np.float64).tocsr()
        df = np.asarray((counts > 0).sum(0)).ravel()
        idf = np.log(1 + (len(texts) - df + .5) / (df + .5))
        lengths = np.asarray(counts.sum(1)).ravel()
        denom = 1.2 * (.25 + .75 * lengths / lengths.mean())
        for i in range(len(texts)):
            a, z = counts.indptr[i:i + 2]
            v = counts.data[a:z]
            counts.data[a:z] = idf[counts.indices[a:z]] * v * 2.2 / (v + denom[i])
        self.bank = counts

    def scores(self, queries, rows=None):
        q = self.vec.transform(queries)
        q.data[:] = 1
        bank = self.bank if rows is None else self.bank[rows]
        return (q @ bank.T).toarray()


def bm25(args):
    records, cards, candidates, ci = bundle(args.data)
    engine = BM25([c["text"] for c in cards])
    vals = {"global": [], "entity": []}
    for st in range(0, len(records), 128):
        scores = engine.scores([r["text"] for r in records[st:st + 128]])
        for j, s in enumerate(scores):
            r, cc = records[st + j], candidates[st + j]
            gold = [ci[g] for g in r["gold"]]
            vals["global"].append(M.expected_metrics(s, gold))
            vals["entity"].append(M.entity_balanced([s[c] for c in cc],
                                                    [c.index(g) for c, g in zip(cc, gold)]))
    test = [i for i, r in enumerate(records) if r["split"] == "test"]
    for protocol, v in vals.items():
        save(args.out, "bm25", protocol, dict(stemmer="porter", k1=1.2, b=.75), None,
             np.asarray(v)[test], [records[i] for i in test])


# ── official DiffRetriever / PromptReps representations (retrieval.baselines) ──

def pooled_sparse(indices, values, vocab):
    from scipy import sparse
    indptr, cols, vals = [0], [], []
    for si, sv in zip(indices, values):
        row = {}
        for t, v in zip(si.reshape(-1), sv.reshape(-1)):
            if v > 0:
                row[int(t)] = max(row.get(int(t), 0), float(v))
        cols.extend(row)
        vals.extend(row.values())
        indptr.append(len(cols))
    return sparse.csr_matrix((np.array(vals, np.float32), np.array(cols), np.array(indptr)),
                             shape=(len(indices), vocab))


def fusion(dense, sparse_scores, top=1000):
    """Union of the top-1000 of each list, min-max scaled within it, equal weights."""
    out, union = np.full_like(dense, -np.inf), np.zeros(len(dense), bool)
    for s in (dense, sparse_scores):
        ix = np.argsort(-s, kind="stable")[:min(top, len(s))]
        scaled = (s[ix] - s[ix].min()) / max(float(s[ix].max() - s[ix].min()), 1e-9)
        out[ix[~union[ix]]] = 0
        out[ix] += .5 * scaled
        union[ix] = True
    return out


def load_official(stage_dir, ids, vocab):
    index, hidden, si, sv = {x: i for i, x in enumerate(ids)}, None, None, None
    for p in sorted(glob.glob(os.path.join(stage_dir, "*.npz"))):
        with np.load(p) as z:
            if hidden is None:
                hidden = np.zeros((len(ids),) + z["repr_hidden"].shape[1:], np.float16)
                si = np.zeros((len(ids),) + z["sparse_indices"].shape[1:], np.int32)
                sv = np.zeros(si.shape, np.float16)
            rows = [(index[x], j) for j, x in enumerate(z["ids"].tolist()) if x in index]
            dst, src = map(list, zip(*rows))
            hidden[dst], si[dst], sv[dst] = z["repr_hidden"][src], z["sparse_indices"][src], z["sparse_values"][src]
    return hidden, pooled_sparse(si, sv, vocab)


def official(args):
    records, cards, candidates, ci = bundle(args.data)
    test = [i for i, r in enumerate(records) if r["split"] == "test"]
    records, candidates = [records[i] for i in test], [candidates[i] for i in test]
    vocab = 126464 if args.model == "llada" else 152064
    root = os.path.join(args.enc, args.model)
    q, qs = load_official(os.path.join(root, "official_query"), [r["input_id"] for r in records], vocab)
    b, bs = load_official(os.path.join(root, "official_passage"),
                          ["bank:" + c["card_id"] for c in cards], vocab)
    modes = ["hybrid"] if args.model == "qwen" else ["dense", "hybrid"]
    vals = {(p, m): [] for p in ("global", "entity") for m in modes}
    bank = _normalize(b)
    n, k, d = bank.shape
    scale = lambda v: (v - v.min(-1, keepdims=True)) / np.maximum(np.ptp(v, axis=-1, keepdims=True), 1e-9)
    for st in range(0, len(q), 64):
        x = _normalize(q[st:st + 64])
        dense_all = ((x.reshape(-1, d) @ bank.reshape(n * k, d).T).reshape(len(x), x.shape[1], n, k)
                     .max(-1).values.clamp(min=0).sum(1).cpu().numpy())      # non-negative MaxSim
        sparse_all = (qs[st:st + len(x)] @ bs.T).toarray()
        for j, (dn, sp) in enumerate(zip(dense_all, sparse_all)):
            r, cc = records[st + j], candidates[st + j]
            gold = [ci[g] for g in r["gold"]]
            gg = [c.index(g) for c, g in zip(cc, gold)]
            dd, ss = np.array([dn[c] for c in cc]), np.array([sp[c] for c in cc])
            if "dense" in modes:
                vals["global", "dense"].append(M.expected_metrics(dn, gold))
                vals["entity", "dense"].append(M.entity_balanced(dd, gg))
            vals["global", "hybrid"].append(M.expected_metrics(fusion(dn, sp), gold))
            vals["entity", "hybrid"].append(M.entity_balanced(.5 * scale(dd) + .5 * scale(ss), gg))
    name = "prompt_" if args.model == "qwen" else f"{args.model}_diff_"
    for (protocol, mode), v in vals.items():
        save(args.out, name + mode, protocol, dict(mode=mode), None, np.asarray(v), records)


# ── table ───────────────────────────────────────────────────────────────────

def table(args):
    print(f"{'method':<22s} {'global: single  adj.  cross.':>30s}   {'entity: single  adj.  cross.':>30s}")
    methods = sorted({os.path.basename(p)[:-5] for p in glob.glob(os.path.join(args.out, "*", "*.json"))})
    for m in methods:
        cells = []
        for protocol in ("global", "entity"):
            p = os.path.join(args.out, protocol, m + ".json")
            cells.append("  ".join(f"{x:6.2f}" for x in M.headline(json.load(open(p))["test"]))
                         if os.path.exists(p) else " " * 22)
        print(f"{m:<22s} {cells[0]:>30s}   {cells[1]:>30s}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("method", choices=["native", "bm25", "official", "table"])
    ap.add_argument("--data", help="benchmark directory (retrieval.data)")
    ap.add_argument("--enc", help="encoding directory (retrieval.encode / retrieval.baselines)")
    ap.add_argument("--model", choices=["dream", "llada", "qwen"])
    ap.add_argument("--contexts", nargs="+", default=["clean", "few"])
    ap.add_argument("--layers", type=int, nargs="+", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    {"native": native, "bm25": bm25, "official": official, "table": table}[args.method](args)


if __name__ == "__main__":
    main()
