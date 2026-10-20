"""Trigger-strength analysis (paper §3.2.4, Fig. 4).

For a rank-one ROME direction with whitened key adj_k = C^-1 k / (k^T C^-1 k), the
fraction of the update activated by a query key k_q is alpha(k_q) = adj_k · k_q
(eq. 10). For each test query we report alpha at its most strongly activated
position (alpha_fire) and the editing effect after applying all directions.

    M1  forward key, single view
    M2  forward + reverse keys, single view
    M3  forward + reverse keys over the relation-masked view family

    python -m editing.trigger --data data/BAKE_qa.json --model llada --layer 7 \
        --cases 0-999 --cov_dir covariance_cache --out_dir results/trigger
"""

import argparse
import csv
import json
import os
import statistics

import torch
import torch.nn.functional as F
from tqdm import tqdm

from editing.editor import (EditConfig, MultiViewEditor, add_outer, optimize_value, restore,
                            snapshot, update_direction)
from util.covariance import load_covariance
from util.data import load_bake
from util.models import load_dlm
from util.tokens import encode, encode_target, first_token_id

METHODS = {"M1": dict(direction="fwd", relation=False),
           "M2": dict(direction="both", relation=False),
           "M3": dict(direction="both", relation=True)}
SENTENCES = ["paraphrase", "forward", "reverse_qa", "reverse_judge", "neighborhood"]


def diagnostic_sentences(dlm, rec, multimask=True):
    """(name, ids, readout position, target id, competitor id)."""
    tok, m = dlm.tokenizer, dlm.mask_id
    out = []

    def add(name, prompt, target, other, n_mask=1, suffix=()):
        ids = encode(tok, prompt) if prompt else []
        if ids and target:
            out.append((name, ids + [m] * n_mask + list(suffix), len(ids),
                        first_token_id(tok, target), first_token_id(tok, other) if other else None))

    add("forward", rec["prompt"], rec["target_new"], rec["target_true"])
    add("paraphrase", rec.get("rephrase"), rec["target_new"], rec["target_true"])
    ans = rec.get("reverse_qa_ans")
    n = max(1, len(encode_target(tok, ans))) if (multimask and ans) else 1
    add("reverse_qa", rec.get("reverse_qa_prompt"), ans, rec.get("reverse_qa_true"), n)
    if rec.get("reverse_judge_prompt"):
        add("reverse_judge", "Answer yes or no: " + rec["reverse_judge_prompt"] + " The answer is",
            "yes", "no", 1, encode(tok, "."))
    neigh = rec.get("neighborhood_prompts") or []
    if neigh:
        add("neighborhood", neigh[0], rec["target_true"], rec["target_new"])
    return out


def directions(dlm, rec, layer, cov, method, args):
    cfg = EditConfig(layers=[layer], lr=args.lr, steps=args.steps, converge=args.converge,
                     weight_decay=args.weight_decay, clamp=args.clamp,
                     subject_token=args.subject_token, templates="none",
                     rel_ratios=tuple(args.rel_ratios), rel_n=args.rel_n, seed=args.seed,
                     **METHODS[method])
    out = []
    for t in MultiViewEditor(dlm, cfg).targets(rec, "bake"):
        z = optimize_value(dlm, layer, t.views, cfg)
        resid, adj = update_direction(dlm, layer, z, t.views.base, t.views.views, 1, cov)
        out.append((t.label, resid, adj))
    return out


@torch.no_grad()
def analyse(dlm, layer, sentence, dirs):
    name, ids, pos, tgt, other = sentence
    keys = dlm.mlp_io(layer, dlm.tensor(ids), None, "in")[0, dlm.offset:]      # [L, d_ff]
    logits0 = dlm.logits(ids)[0, pos].float()
    snap = snapshot(dlm, [layer])
    for _, resid, adj in dirs:                       # all directions of the method together
        add_outer(dlm, layer, resid, adj)
    logits1 = dlm.logits(ids)[0, pos].float()
    restore(dlm, snap)
    lp1 = F.log_softmax(logits1, -1)
    rows = []
    for label, _, adj in dirs:
        alpha = keys @ adj
        fire = int(alpha.abs().argmax())
        rows.append({"direction": label, "alpha_fire": float(alpha[fire]), "fire_pos": fire,
                     "delta_logit": float(logits1[tgt] - logits0[tgt]),
                     "logodds_post": float(lp1[tgt] - lp1[other]) if other is not None else None,
                     "hit": int(logits1.argmax()) == tgt})
    return rows


def parse_cases(s, n):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return [i for i in out if 0 <= i < n]


def summarize(records):
    """Mean alpha_fire / effect per (method, sentence, direction)."""
    groups = {}
    for r in records:
        groups.setdefault((r["method"], r["sentence"], r["direction"]), []).append(r)
    rows = []
    for (m, s, d), rs in sorted(groups.items()):
        lo = [r["logodds_post"] for r in rs if r["logodds_post"] is not None]
        rows.append({"method": m, "sentence": s, "direction": d, "n": len(rs),
                     "alpha_fire": statistics.fmean(r["alpha_fire"] for r in rs),
                     "delta_logit": statistics.fmean(r["delta_logit"] for r in rs),
                     "logodds_post": statistics.fmean(lo) if lo else None,
                     "hit_rate": statistics.fmean(float(r["hit"]) for r in rs)})
    return rows


def plot(rows, out):
    """Fig. 4: forward-type queries read the forward key, reverse queries the reverse key."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = {}
    for r in rows:
        want = "rev" if r["sentence"].startswith("reverse") else "fwd"
        key = (r["method"], r["sentence"])
        if r["direction"] == want or key not in pick:
            pick[key] = r
    sents = [s for s in SENTENCES if any(k[1] == s for k in pick)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.8 / len(METHODS)
    for ax, field, title in [(axes[0], "alpha_fire", "trigger strength α_fire"),
                             (axes[1], "logodds_post", "log p(o_new) − log p(o_true)")]:
        for i, m in enumerate(METHODS):
            ys = [pick.get((m, s), {}).get(field) or 0.0 for s in sents]
            ax.bar([j + i * width for j in range(len(sents))], ys, width, label=m)
        ax.set_xticks([j + width for j in range(len(sents))])
        ax.set_xticklabels(sents, rotation=20)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"saved -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="llada")
    ap.add_argument("--layer", type=int, default=7)
    ap.add_argument("--cases", default="0-999")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--cov_dir", default="")
    ap.add_argument("--subject_token", default="last", choices=["first", "mean", "last"])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--converge", type=float, default=1e-2)
    ap.add_argument("--lr", type=float, default=5e-2)
    ap.add_argument("--weight_decay", type=float, default=0.5)
    ap.add_argument("--clamp", type=float, default=3.0)
    ap.add_argument("--rel_ratios", type=float, nargs="+", default=[0.4, 0.7])
    ap.add_argument("--rel_n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--single_mask_reverse", action="store_true")
    ap.add_argument("--out_dir", default="results/trigger")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dlm = load_dlm(args.model, args.device)
    data = load_bake(args.data)
    cov = load_covariance(args.cov_dir, dlm.model_path, [args.layer])[args.layer]
    records = []
    for ci in tqdm(parse_cases(args.cases, len(data)), desc="cases"):
        rec = data[ci]
        sents = diagnostic_sentences(dlm, rec, not args.single_mask_reverse)
        for method in args.methods:
            dirs = directions(dlm, rec, args.layer, cov, method, args)
            if not dirs:
                continue
            for s in sents:
                for row in analyse(dlm, args.layer, s, dirs):
                    records.append({"case_id": rec["case_id"], "method": method,
                                    "sentence": s[0], **row})
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "trigger_records.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    rows = summarize(records)
    with open(os.path.join(args.out_dir, "trigger_summary.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    for r in rows:
        print(f"  {r['method']} {r['sentence']:<14s} {r['direction']}  n={r['n']:4d}  "
              f"alpha_fire={r['alpha_fire']:+.3f}  dlogit={r['delta_logit']:+.3f}  "
              f"hit={r['hit_rate']:.3f}")
    plot(rows, os.path.join(args.out_dir, "trigger.png"))


if __name__ == "__main__":
    main()
