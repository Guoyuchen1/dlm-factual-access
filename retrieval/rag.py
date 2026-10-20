"""Natural comparison-question RAG (paper App. F.2, Table 20).

Each retriever ranks the sentences of a question's own ten-paragraph distractor
context and returns two; a frozen Qwen2.5-7B-Instruct reader answers from them.
Readout settings are transferred from the card benchmark, not tuned here.

    python -m retrieval.rag retrieve --data data/retrieval/natural --enc runs/retrieval/natural \
        --out results/retrieval/natural
    python -m retrieval.rag generate --data data/retrieval/natural --out results/retrieval/natural
    python -m retrieval.rag report   --out results/retrieval/natural
"""

import argparse
import glob
import json
import os
import re
import string
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from retrieval import metrics as M
from retrieval.common import DEVICE, MODELS, SEED_DOMAINS, readl, writej, writel
from retrieval.encode import load_stage
from retrieval.evaluate import BM25, fusion, load_official

# method: (model, context, layer, position, one ranking per entity)
NATIVE = {
    "dream_l0": ("dream", "clean", 0, "subject_last", True),
    "dream_subject": ("dream", "few", 27, "subject_mean", True),
    "dream_pool": ("dream", "few", 27, "prompt_mean", False),
    "llada_l0": ("llada", "clean", 0, "subject_last", True),
    "llada_subject": ("llada", "few", 31, "subject_mean", True),
    "llada_pool": ("llada", "few", 32, "prompt_mean", False),
    "qwen_pool": ("qwen", "few", 28, "prompt_mean", False),
}
OFFICIAL = {"dream_diff_dense": ("dream", "dense"), "dream_diff_hybrid": ("dream", "hybrid"),
            "llada_diff_dense": ("llada", "dense"), "llada_diff_hybrid": ("llada", "hybrid"),
            "prompt_hybrid": ("qwen", "hybrid")}
BUDGET = 2


def rank(score, multi, n_targets):
    if multi:
        ranks = [np.argsort(-np.round(s, 6), kind="stable") for s in score[:n_targets]]
        return M.merge_rankings(ranks, BUDGET)
    return np.argsort(-np.round(score[0], 6), kind="stable")[:BUDGET].tolist()


def persist(out, method, queries, docs, cand, picks, params):
    rows = []
    for q, cc, pick in zip(queries, cand, picks):
        ev = [docs[cc[j]]["doc_id"] for j in pick]
        got, gold = set(ev), set(q["gold"])
        rows.append(dict(input_id=q["input_id"], dataset=q["dataset"], split=q["split"], evidence=ev,
                         support_recall=len(got & gold) / len(gold),
                         both_titles=float(all(got & set(g) for g in q["gold_groups"]))))
    writel(os.path.join(out, "retrieval", f"{method}.jsonl"), rows)
    summ = {}
    for ds in sorted({r["dataset"] for r in rows}):
        t = [r for r in rows if r["dataset"] == ds and r["split"] == "test"]
        summ[ds] = dict(n=len(t), support_recall=float(np.mean([r["support_recall"] for r in t])),
                        both_titles=float(np.mean([r["both_titles"] for r in t])))
    writej(os.path.join(out, "retrieval", f"{method}.json"), dict(method=method, params=params, test=summ))
    print(method, json.dumps(summ))


def retrieve(args):
    docs = readl(os.path.join(args.data, "docs.jsonl"))
    queries = readl(os.path.join(args.data, "queries.jsonl"))
    index = {d["doc_id"]: i for i, d in enumerate(docs)}
    cand = [[index[x] for x in q["candidates"]] for q in queries]
    qids, dids = [q["input_id"] for q in queries], [d["input_id"] for d in docs]
    torch.backends.cuda.matmul.allow_tf32 = False

    for method, (model, ctx, layer, pos, multi) in NATIVE.items():
        qdir = os.path.join(args.enc, model, f"{ctx}_query")
        if not os.path.exists(os.path.join(qdir, "complete.json")):
            continue
        p = ["subject_mean", "subject_last", "prompt_mean"].index(pos)
        q = F.normalize(torch.as_tensor(load_stage(qdir, layer, qids)[:, :, p], dtype=torch.float32,
                                        device=DEVICE), dim=-1)
        b = F.normalize(torch.as_tensor(load_stage(os.path.join(args.enc, model, f"{ctx}_passage"),
                                                   layer, dids)[:, 0, p],
                                        dtype=torch.float32, device=DEVICE), dim=-1)
        picks = [rank((q[i] @ b[torch.tensor(cc, device=DEVICE)].T).cpu().numpy(), multi,
                      len(queries[i]["targets"])) for i, cc in enumerate(cand)]
        persist(args.out, method, queries, docs, cand, picks, dict(model=model, context=ctx,
                                                                  layer=layer, position=pos))

    bm = BM25([d["text"] for d in docs])
    picks = [rank(bm.scores([q["text"]], cc), False, 1) for q, cc in zip(queries, cand)]
    persist(args.out, "bm25", queries, docs, cand, picks, dict(stemmer="porter", k1=1.2, b=.75))

    for method, (model, mode) in OFFICIAL.items():
        qdir = os.path.join(args.enc, model, "official_query")
        if not os.path.exists(os.path.join(qdir, "complete.json")):
            continue
        vocab = 126464 if model == "llada" else 152064
        q, qs = load_official(qdir, qids, vocab)
        b, bs = load_official(os.path.join(args.enc, model, "official_passage"), dids, vocab)
        qt = F.normalize(torch.as_tensor(q, dtype=torch.float32, device=DEVICE), dim=-1)
        bt = F.normalize(torch.as_tensor(b, dtype=torch.float32, device=DEVICE), dim=-1)
        picks = []
        for i, cc in enumerate(cand):
            ix = torch.tensor(cc, device=DEVICE)
            dense = torch.einsum("qd,ckd->qck", qt[i], bt[ix]).max(-1).values.clamp(min=0).sum(0).cpu().numpy()
            score = dense if mode == "dense" else fusion(dense, (qs[i] @ bs[cc].T).toarray()[0])
            picks.append(np.argsort(-np.round(score, 6), kind="stable")[:BUDGET].tolist())
        persist(args.out, method, queries, docs, cand, picks, dict(model=model, mode=mode))


# ── reader ──────────────────────────────────────────────────────────────────

def normalize(text):
    text = "".join(" " if c in string.punctuation else c for c in text.lower())
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def em_f1(pred, answers):
    em = f1 = 0.0
    for a in answers:
        p, g = normalize(pred), normalize(a)
        em = max(em, float(p == g))
        common = sum((Counter(p.split()) & Counter(g.split())).values())
        f1 = max(f1, 0.0 if not common else 2 * common / max(len(p.split()) + len(g.split()), 1))
    return em, f1


def reader_prompt(question, evidence, docs):
    parts = ["Answer the question using the evidence. Return only the shortest answer; do not explain."]
    if evidence:
        parts.append("Evidence:")
        parts += [f"[{i}] {docs[d]['text']}" for i, d in enumerate(evidence, 1)]
    return "\n".join(parts + [f"Question: {question}", "Answer:"])


@torch.no_grad()
def generate(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    docs = {d["doc_id"]: d for d in readl(os.path.join(args.data, "docs.jsonl"))}
    queries = [q for q in readl(os.path.join(args.data, "queries.jsonl")) if q["split"] == "test"]
    retrieved = {os.path.basename(p)[:-6]: {r["input_id"]: r["evidence"] for r in readl(p)}
                 for p in glob.glob(os.path.join(args.out, "retrieval", "*.jsonl"))}
    tasks = []
    for q in queries:
        tasks += [(m, q, ev[q["input_id"]]) for m, ev in sorted(retrieved.items())]
        tasks += [("oracle", q, [g[0] for g in q["gold_groups"]]), ("closedbook", q, [])]
    path, rev = MODELS["qwen"]
    tok = AutoTokenizer.from_pretrained(path, revision=rev, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path, revision=rev, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", device_map="auto").eval()
    rows = []
    for st in range(0, len(tasks), args.batch):
        batch = tasks[st:st + args.batch]
        texts = [tok.apply_chat_template(
            [{"role": "system", "content": "You are a precise question-answering reader."},
             {"role": "user", "content": reader_prompt(q["text"], ev, docs)}],
            tokenize=False, add_generation_prompt=True) for _, q, ev in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=1536, return_tensors="pt").to(model.device)
        out = model.generate(**enc, do_sample=False, max_new_tokens=24, pad_token_id=tok.eos_token_id)
        for (m, q, ev), ans in zip(batch, tok.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                                            skip_special_tokens=True)):
            ans = ans.strip().split("\n")[0].strip()
            em, f1 = em_f1(ans, q.get("answers", [q["answer"]]))
            rows.append(dict(method=m, input_id=q["input_id"], dataset=q["dataset"], evidence=ev,
                             prediction=ans, em=em, f1=f1))
    writel(os.path.join(args.out, "generation.jsonl"), rows)


def report(args):
    ret = {os.path.basename(p)[:-6]: {r["input_id"]: r for r in readl(p)}
           for p in glob.glob(os.path.join(args.out, "retrieval", "*.jsonl"))}
    gen = {}
    for r in readl(os.path.join(args.out, "generation.jsonl")):
        gen.setdefault(r["method"], {})[r["input_id"]] = r
    datasets = sorted({r["dataset"] for g in gen.values() for r in g.values()})
    table = {}
    for ds in datasets:
        print(f"\n{ds}\n  {'method':<20s} {'Sup.R@2':>8s} {'Both@2':>8s} {'EM':>7s} {'F1':>7s}")
        for m in sorted(gen):
            ids = [i for i, r in gen[m].items() if r["dataset"] == ds]
            row = dict(em=np.mean([gen[m][i]["em"] for i in ids]), f1=np.mean([gen[m][i]["f1"] for i in ids]))
            if m in ret:
                row.update(support_recall=np.mean([ret[m][i]["support_recall"] for i in ids]),
                           both_titles=np.mean([ret[m][i]["both_titles"] for i in ids]))
            table.setdefault(ds, {})[m] = {k: float(v) for k, v in row.items()}
            fmt = lambda k: f"{100 * row[k]:8.2f}" if k in row else f"{'-':>8s}"
            print(f"  {m:<20s} {fmt('support_recall')} {fmt('both_titles')} {fmt('em')} {fmt('f1')}")
    contrasts = {}
    for a, b in args.compare:
        for ds in datasets:
            ids = sorted(i for i, r in gen.get(a, {}).items() if r["dataset"] == ds and i in gen.get(b, {}))
            for k, (src, field) in enumerate([(ret, "both_titles"), (gen, "f1")]):
                if a in src and b in src:
                    contrasts[f"{a}-{b}:{ds}:{field}"] = M.bootstrap_delta(
                        [src[a][i][field] for i in ids], [src[b][i][field] for i in ids],
                        seed=SEED_DOMAINS + k)
    writej(os.path.join(args.out, "table.json"), dict(table=table, paired_ci=contrasts))
    for k, v in contrasts.items():
        print(f"  {k}: delta={100 * v['delta']:+.2f}  CI95=[{100 * v['ci95'][0]:.2f}, {100 * v['ci95'][1]:.2f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["retrieve", "generate", "report"])
    ap.add_argument("--data")
    ap.add_argument("--enc")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--compare", nargs=2, action="append", metavar=("A", "B"),
                    help="paired bootstrap pairs (default: dream_l0 vs dream_diff_hybrid and vs bm25)")
    args = ap.parse_args()
    args.compare = args.compare or [["dream_l0", "dream_diff_hybrid"], ["dream_l0", "bm25"]]
    {"retrieve": retrieve, "generate": generate, "report": report}[args.step](args)


if __name__ == "__main__":
    main()
