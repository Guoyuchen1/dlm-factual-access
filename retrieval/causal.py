"""Causal role of layer-0 relation messages in evidence selection (paper App. F.3).

On Dream-7B-Instruct (float32, film-only benchmark) the query-side layer-0 attention
contribution of the relation tokens to every subject position,

    m_R(i) = W_O concat_h( sum_{t in R} a_{h,i,t} v_{h,t} ),

is subtracted (no re-normalisation of the other edges) while the card index stays
fixed. Controls: native random token sets of matched attention mass, exact-mass
re-weighted random sets, a norm-matched random message, clean add-back (an
algebraic check), a norm-matched message of a different relation of the same
entity (donor transfer), and removal of former/latter or all template messages.
Readouts: L0 residual (h0), L2 residual (h2) and the true L1 MLP key (key1),
each at the last subject token.

    python -m retrieval.causal run      --data data/retrieval/film --out runs/retrieval/causal
    python -m retrieval.causal evaluate --data data/retrieval/film --out runs/retrieval/causal
"""

import argparse
import glob
import hashlib
import importlib
import math
import os
import re
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from retrieval import metrics as M
from retrieval.common import DEVICE, MODELS, SEED_STATS, readl, writej
from retrieval.data import FILM
from retrieval.encode import char_to_tokens, span_tokens
from retrieval.evaluate import bundle

READOUTS = ["h0", "h2", "key1"]
CONDITIONS = ["clean", "relation_zero", "random_mass_0", "random_mass_1", "random_mass_2",
              "random_mass_exact_0", "random_mass_exact_1", "random_mass_exact_2", "random_norm",
              "relation_restore", "wrong_relation_restore", "reference_zero", "template_zero"]
RANDOM_DRAWS = 256
NAMES = ["card_r1", "entity_r1", "relation_r1", "relation_margin", "donor_margin", "donor_r1",
         "global_all2", "global_all4", "entity_all2"]


class _Stop(Exception):
    pass


def token_sets(tok, r):
    """Subject, relation, reference (former/latter), eligible-random and template tokens."""
    text = r["text"]
    ids, offsets, is_bytes = char_to_tokens(tok, text)
    pos = lambda s: span_tokens(text, offsets, is_bytes, s)
    subjects = [pos(t["subject_span"]) for t in r["targets"]]
    relations = sorted({i for t in r["targets"] for i in pos(t["relation_span"])})
    refs = []
    if r["layout"] == "crossed":
        for w in ("former", "latter"):
            a = text.rindex(w)
            refs += pos([a, a + len(w)])
    union = sorted({i for s in subjects for i in s})
    excluded = set(union + relations + refs)
    eligible = [i for i in range(len(ids)) if i not in excluded and ids[i] not in tok.all_special_ids]
    return dict(ids=ids, subjects=subjects, subject_union=union, relations=relations,
                references=refs, eligible=eligible, input_id=r["input_id"],
                template=[i for i in range(len(ids)) if i not in union])


def donors(primary):
    """Same entity and template, a different requested relation."""
    by_id = {r["input_id"]: r for r in primary}
    dual = {(r["counterfactual_group"], r["swap"]): r for r in primary if r["kind"] == "dual"}
    out = {}
    for r in primary:
        if r["kind"] == "single":
            parts = r["input_id"].split(":")
            parts[2] = FILM[(FILM.index(parts[2]) + 1) % 4]
            d = by_id[":".join(parts)]
        else:
            d = dual[(r["counterfactual_group"], 1 - r["swap"])]
            assert Counter(re.findall(r"\w+", r["text"].lower())) == Counter(re.findall(r"\w+", d["text"].lower()))
        out[r["input_id"]] = d
    return out


def batch(tok, infos, device):
    L = max(len(x["ids"]) for x in infos)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((len(infos), L), pad_id, dtype=torch.long)
    pad = torch.ones((len(infos), L), dtype=torch.bool)
    shifted = []
    for b, x in enumerate(infos):                    # left padding
        st = L - len(x["ids"])
        ids[b, st:] = torch.tensor(x["ids"])
        pad[b, st:] = False
        row = {k: [i + st for i in x[k]] for k in ("subject_union", "relations", "references",
                                                   "eligible", "template")}
        row["subjects"] = [[i + st for i in s] for s in x["subjects"]]
        row["input_id"] = x["input_id"]
        shifted.append(row)
    pad = pad.to(device)
    mask = torch.zeros(len(infos), 1, L, L, dtype=torch.float32, device=device)
    mask.masked_fill_(pad[:, None, None, :], torch.finfo(torch.float32).min)
    mask.masked_fill_(pad[:, None, :, None], torch.finfo(torch.float32).min)
    return ids.to(device), mask, shifted


class Capture:
    """h0 / h2 residuals and the L1 MLP key, at the last token of every subject."""

    def __init__(self, model, infos):
        self.model, self.infos, self.buf = model, infos, {}

    def read(self, h):
        out = []
        for b, info in enumerate(self.infos):
            vals = [h[b, s[-1]] for s in info["subjects"]]
            vals += [torch.zeros_like(vals[0])] * (2 - len(vals))
            out.append(torch.stack(vals))
        return torch.stack(out).detach().clone()

    def run(self, ids, mask):
        layers = self.model.model.layers

        def hidden(name, stop=False):
            def hook(mod, inp, out):
                self.buf[name] = self.read(out[0] if isinstance(out, tuple) else out)
                if stop:
                    raise _Stop
            return hook
        hs = [layers[0].register_forward_hook(hidden("h0")),
              layers[2].register_forward_hook(hidden("h2", True)),
              layers[1].mlp.down_proj.register_forward_pre_hook(
                  lambda mod, inp: self.buf.update(key1=self.read(inp[0])))]
        try:
            with torch.inference_mode():
                self.model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        except _Stop:
            pass
        finally:
            for h in hs:
                h.remove()
        return self.buf


def random_subsets(eligible, count, query_id, seed):
    rs = int.from_bytes(hashlib.sha256(f"{SEED_STATS}:{seed}:{query_id}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(rs)
    return np.stack([rng.choice(eligible, count, replace=False) for _ in range(RANDOM_DRAWS)])


class Surgery:
    """Recompute layer-0 attention, split its output into per-edge-set messages, and
    subtract / add them at the subject rows of the first ``n_real`` batch rows."""

    def __init__(self, model, infos, n_real):
        self.model, self.infos, self.n_real = model, infos, n_real
        self.module = model.model.layers[0].self_attn
        self.impl = importlib.import_module(self.module.__class__.__module__)
        self.mode, self.c, self.meta, self.error, self.manual = "prepare", {}, [], None, None

    def prepare(self, module, args, kwargs):
        if self.mode != "prepare":
            return
        x = kwargs.get("hidden_states", args[0] if args else None)
        b, t, _ = x.shape
        q = module.q_proj(x).view(b, t, module.num_heads, module.head_dim).transpose(1, 2)
        k = module.k_proj(x).view(b, t, module.num_key_value_heads, module.head_dim).transpose(1, 2)
        v = module.v_proj(x).view(b, t, module.num_key_value_heads, module.head_dim).transpose(1, 2)
        pe = kwargs.get("position_embeddings")
        cos, sin = module.rotary_emb(v, kwargs["position_ids"]) if pe is None else pe
        q, k = self.impl.apply_rotary_pos_emb(q, k, cos, sin)
        k = self.impl.repeat_kv(k, module.num_key_value_groups)
        v = self.impl.repeat_kv(v, module.num_key_value_groups)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(module.head_dim)
        if kwargs.get("attention_mask") is not None:
            logits = logits + kwargs["attention_mask"]
        a = logits.softmax(-1)
        self.manual = module.o_proj((a @ v).transpose(1, 2).reshape(b, t, module.hidden_size))
        names = ["relation", "reference", "template"] + [f"random{s}" for s in range(3)] + [f"exact{s}" for s in range(3)]
        c = {n: torch.zeros_like(x) for n in names}
        for bi, info in enumerate(self.infos):
            qr = torch.as_tensor(info["subject_union"], device=x.device)
            w = a[bi].index_select(1, qr)                                   # [H, S, T]
            msg = lambda weights: module.o_proj((weights @ v[bi]).transpose(0, 1).reshape(len(qr), module.hidden_size))
            rm = torch.zeros_like(w)
            rm[..., info["relations"]] = 1
            rel_mass = (w * rm).sum(-1)
            c["relation"][bi, qr] = msg(w * rm)
            for name, key in (("reference", "references"), ("template", "template")):
                mm = torch.zeros_like(w)
                mm[..., info[key]] = 1
                c[name][bi, qr] = msg(w * mm)
            meta = dict(input_id=info["input_id"], relation_attention_mass=float(rel_mass.mean()))
            if bi < self.n_real:
                for s in range(3):
                    subsets = torch.as_tensor(random_subsets(info["eligible"], len(info["relations"]),
                                                             info["input_id"], s), device=x.device)
                    masses = w[..., subsets].sum(-1)                         # [H, S, draws]
                    chosen = subsets[(masses - rel_mass[..., None]).abs().argmin(-1)]
                    rmask = torch.zeros_like(w).scatter_(-1, chosen, 1.0)
                    c[f"random{s}"][bi, qr] = msg(w * rmask)
                    sel = logits[bi].index_select(1, qr).masked_fill(rmask == 0, float("-inf"))
                    exact = sel.softmax(-1) * rel_mass[..., None]            # mass-matched re-weighting
                    c[f"exact{s}"][bi, qr] = msg(exact)
                    meta[f"random{s}_mass_relative_error"] = float(
                        (((w * rmask).sum(-1) - rel_mass).abs() / rel_mass.clamp(min=1e-9)).mean())
            self.meta.append(meta)
        c["wrong"] = torch.zeros_like(x)
        for bi in range(self.n_real):                                        # donors follow the real rows
            for src, dst in zip(self.infos[bi + self.n_real]["subjects"], self.infos[bi]["subjects"]):
                assert len(src) == len(dst)
                c["wrong"][bi, dst] = c["relation"][bi + self.n_real, src]
        norm = c["relation"].norm(dim=-1, keepdim=True)
        for src, dst in (("random0", "random_norm"), ("wrong", "wrong_norm")):
            c[dst] = c[src] * norm / c[src].norm(dim=-1, keepdim=True).clamp(min=1e-12)
        self.c = c

    def alter(self, module, args, out):
        if self.mode == "prepare":
            real = out[0]
            self.error = max(float(((self.manual[bi, i["subject_union"]] - real[bi, i["subject_union"]]).norm(dim=-1)
                                    / real[bi, i["subject_union"]].norm(dim=-1).clamp(min=1e-9)).max())
                             for bi, i in enumerate(self.infos))
            assert self.error < 1e-4, self.error            # manual attention == native SDPA
            self.manual = None
            return None
        if self.mode == "clean":
            return None
        c = self.c
        change = {
            "relation_zero": -c["relation"],
            "random_mass_0": -c["random0"], "random_mass_1": -c["random1"], "random_mass_2": -c["random2"],
            "random_mass_exact_0": -c["exact0"], "random_mass_exact_1": -c["exact1"],
            "random_mass_exact_2": -c["exact2"], "random_norm": -c["random_norm"],
            "relation_restore": -c["relation"] + c["relation"],
            "wrong_relation_restore": -c["relation"] + c["wrong_norm"],
            "reference_zero": -c["reference"], "template_zero": -c["template"],
        }[self.mode]
        h = out[0].clone()
        h[:self.n_real] += change[:self.n_real]
        return (h, *out[1:])

    def __enter__(self):
        self.handles = [self.module.register_forward_pre_hook(self.prepare, with_kwargs=True),
                        self.module.register_forward_hook(self.alter)]
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()


def run(args):
    from transformers import AutoModel, AutoTokenizer
    torch.manual_seed(SEED_STATS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = readl(os.path.join(args.data, "inputs.jsonl"))
    primary = [r for r in rows if r["kind"] in ("single", "dual")]
    donor = donors(primary)
    path, rev = MODELS["dream"]
    tok = AutoTokenizer.from_pretrained(path, revision=rev, trust_remote_code=True)
    model = AutoModel.from_pretrained(path, revision=rev, trust_remote_code=True, torch_dtype=torch.float32,
                                      attn_implementation="sdpa").to(args.device).eval()
    bank = [r for r in rows if r["kind"] == "bank"]
    queries = [r for r in primary if r["split"] == "test"]
    info = {r["input_id"]: token_sets(tok, r) for r in bank + queries + [donor[q["input_id"]] for q in queries]}

    bank.sort(key=lambda r: (len(info[r["input_id"]]["ids"]), r["input_id"]))
    for i in tqdm(range(0, len(bank), args.batch), desc="bank"):
        out = os.path.join(args.out, "bank", f"{i:06d}.npz")
        if os.path.exists(out):
            continue
        group = bank[i:i + args.batch]
        ids, mask, sh = batch(tok, [info[r["input_id"]] for r in group], args.device)
        vals = Capture(model, sh).run(ids, mask)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, ids=np.array([r["input_id"] for r in group]),
                 **{k: v[:, 0].cpu().numpy() for k, v in vals.items()})

    queries.sort(key=lambda r: (len(info[r["input_id"]]["ids"]), r["input_id"]))
    for i in tqdm(range(0, len(queries), args.batch), desc="queries"):
        out = os.path.join(args.out, "queries", f"{i:06d}.npz")
        if os.path.exists(out):
            continue
        group = queries[i:i + args.batch]
        dons = [donor[r["input_id"]] for r in group]
        ids, mask, sh = batch(tok, [info[r["input_id"]] for r in group + dons], args.device)
        buffers = {k: [] for k in READOUTS}
        with torch.inference_mode(), Surgery(model, sh, len(group)) as surgery:
            clean = Capture(model, sh).run(ids, mask)
            for cond in CONDITIONS:
                surgery.mode = cond
                vals = clean if cond == "clean" else Capture(model, sh).run(ids, mask)
                if cond == "relation_restore":
                    assert all(torch.equal(vals[k], clean[k]) for k in READOUTS), "add-back mismatch"
                for k in READOUTS:
                    buffers[k].append(vals[k][:len(group)].cpu().numpy())
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, ids=np.array([r["input_id"] for r in group]),
                 donor_ids=np.array([r["input_id"] for r in dons]),
                 **{k: np.stack(v, axis=1) for k, v in buffers.items()})
        writej(out[:-4] + ".matching.json", dict(manual_attention_error=surgery.error,
                                                 rows=surgery.meta[:len(group)]))


def row_metrics(scores, r, donor, cand, ci):
    gold, dgold = [ci[g] for g in r["gold"]], [ci[g] for g in donor["gold"]]
    per_slot, local, lgold = [], [], []
    for j in range(len(r["targets"])):
        s, cc = scores[j], cand[j]
        ls, gi, di = s[cc], cc.index(gold[j]), cc.index(dgold[j])
        rounded = np.round(s.astype(np.float64), 6)
        top = np.flatnonzero(rounded == rounded.max())
        wrong = [i for i in range(len(cc)) if i != gi]
        per_slot.append([M.inclusion(s, gold[j], 1), float(np.isin(top, cc).mean()), M.inclusion(ls, gi, 1),
                         float(ls[gi] - ls[wrong].max()), float(s[gold[j]] - s[dgold[j]]),
                         M.inclusion(ls, di, 1)])
        local.append(ls)
        lgold.append(gi)
    g = M.balanced_metrics(scores[:len(gold)], gold, r["input_id"])
    e = M.entity_balanced(local, lgold)
    return np.r_[np.mean(per_slot, 0), g[M.NAMES.index("all@2")], g[M.NAMES.index("all@4")],
                 e[M.NAMES.index("all@2")]]


def evaluate(args):
    records, cards, candidates, ci = bundle(args.data)
    lookup = {r["input_id"]: r for r in records}
    cand = {r["input_id"]: c for r, c in zip(records, candidates)}
    test = [r for r in records if r["split"] == "test"]
    qi = {r["input_id"]: i for i, r in enumerate(test)}
    arrays, report = {}, {}
    for ro in READOUTS:
        bank = None
        for p in sorted(glob.glob(os.path.join(args.out, "bank", "*.npz"))):
            with np.load(p) as z:
                if bank is None:
                    bank = np.zeros((len(cards), z[ro].shape[-1]), np.float32)
                for i, s in enumerate(z["ids"]):
                    bank[ci[str(s).removeprefix("bank:")]] = z[ro][i]
        b = F.normalize(torch.as_tensor(bank, device=DEVICE), dim=-1)
        values = np.empty((len(test), len(CONDITIONS), len(NAMES)))
        for p in sorted(glob.glob(os.path.join(args.out, "queries", "*.npz"))):
            with np.load(p) as z:
                scores = (F.normalize(torch.as_tensor(z[ro], device=DEVICE), dim=-1) @ b.T).cpu().numpy()
                for j, s in enumerate(z["ids"]):
                    iid = str(s)
                    for k in range(len(CONDITIONS)):
                        values[qi[iid], k] = row_metrics(scores[j, k], lookup[iid],
                                                         lookup[str(z["donor_ids"][j])], cand[iid], ci)
        arrays[ro] = values
        report[ro] = {c: M.summarize(values[:, k], test, 2000, SEED_STATS, NAMES)
                      for k, c in enumerate(CONDITIONS)}
    contrasts = {}
    col = NAMES.index
    for ro, v in arrays.items():
        at = lambda c: v[:, CONDITIONS.index(c)]
        exact = np.mean([at(f"random_mass_exact_{j}") for j in range(3)], axis=0)
        contrasts[ro] = dict(
            primary_exact_mass_minus_relation=M.paired(exact, at("relation_zero"), test, col("relation_r1")),
            norm_minus_relation=M.paired(at("random_norm"), at("relation_zero"), test, col("relation_r1")),
            relation_minus_clean_entity=M.paired(at("relation_zero"), at("clean"), test, col("entity_r1")),
            wrong_minus_clean_donor_r1=M.paired(at("wrong_relation_restore"), at("clean"), test, col("donor_r1")))
    prim = contrasts["h0"]["primary_exact_mass_minus_relation"]
    for layout, p in zip(prim, M.holm([prim[l]["p_two_sided"] for l in prim])):
        prim[layout]["p_holm"] = p
    writej(os.path.join(args.out, "causal_results.json"), dict(conditions=report, contrasts=contrasts))
    for ro in READOUTS:
        print(ro, {c: [round(100 * report[ro][c][l]["metrics"]["relation_r1"]["mean"], 2) for l in M.LAYOUTS]
                   for c in ("clean", "relation_zero", "random_norm", "wrong_relation_restore")})
    figure(arrays["h0"], test, os.path.join(args.out, "causal_h0.png"))


def figure(v, records, path):
    """Relation R@1 (bars) and entity R@1 (diamonds): Clean / Removed / Mass-matched / Norm-matched."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    at = lambda c: v[:, CONDITIONS.index(c)]
    conds = {"C": at("clean"), "R": at("relation_zero"),
             "M": np.mean([at(f"random_mass_exact_{j}") for j in range(3)], axis=0), "N": at("random_norm")}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, layout in zip(axes, M.LAYOUTS):
        ix = [i for i, r in enumerate(records) if r["layout"] == layout]
        for j, (name, x) in enumerate(conds.items()):
            ax.bar(j, 100 * x[ix, NAMES.index("relation_r1")].mean(), color="tab:blue")
            ax.plot(j, 100 * x[ix, NAMES.index("entity_r1")].mean(), "D", color="black")
        ax.axhline(25, ls="--", color="gray")
        ax.set_xticks(range(4))
        ax.set_xticklabels(list(conds))
        ax.set_title(layout)
    axes[0].set_ylabel("Accuracy (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["run", "evaluate"])
    ap.add_argument("--data", required=True, help="film-only benchmark (retrieval.data film)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    {"run": run, "evaluate": evaluate}[args.step](args)


if __name__ == "__main__":
    main()
