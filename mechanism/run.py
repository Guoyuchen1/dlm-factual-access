"""Mechanism analyses of factual access in masked DLMs (paper §2, App. B).

    python -m mechanism.run window     --model llada  # Fig. 2  sliding-window trace by token role
    python -m mechanism.run layerwise  --model llada  # Fig. 3  single-layer restoration (subject)
    python -m mechanism.run layerwise  --restore mask # Fig. 8  same at the [MASK] readout
    python -m mechanism.run decompose  --model llada  # Fig. 5  early-block decomposition
    python -m mechanism.run peaks      --model llada  # Fig. 6  selective peak restoration
    python -m mechanism.run cross_peak --model llada  # Fig. 7  restore one peak, block the other
    python -m mechanism.run surgery    --model llada  # Tab. 1  layer-0 attention surgery
    python -m mechanism.run role_trace --model dream  # Fig. 9  1-D trace at role positions
    python -m mechanism.run role_trace --model llada --side subject   # Fig. 10

All facts come from the first ``--n_facts`` CounterFact cases that pass the
filters (p_clean >= --min_clean, p_clean - p_corrupt >= --min_effect).
"""

import argparse
import json
import os

import numpy as np
from tqdm import tqdm

from mechanism import plots
from mechanism.surgery import MODES, surgery_ie
from mechanism.tracing import KINDS, Tracer, align, expand, prepare_facts, window
from util.models import load_dlm


def mean_sem(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
    return (float(v.mean()), float(v.std() / np.sqrt(len(v)))) if len(v) else (np.nan, 0.0)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    print(f"saved -> {path}")


# ── Fig. 2: sliding window, averaged per token role ───────────────────────

def cmd_window(dlm, exs, args):
    n = dlm.n_layers
    roles = ["subject", "relation", "other"]
    acc = {k: np.zeros((n, 3)) for k in KINDS}
    cnt = {k: np.zeros((n, 3)) for k in KINDS}
    for ex in tqdm(exs, desc="window trace"):
        tr = Tracer(dlm, ex)
        s0, s1 = ex.spans["subject"]
        pos_role = [(p, 0 if s0 <= p < s1 else 1 if p >= s1 else 2) for p in range(ex.readout)]
        for kind in KINDS:
            for c in range(n):
                sites = [(kind, l) for l in window(c, args.window, n, symmetric=True)]
                for p, r in pos_role:
                    acc[kind][c, r] += tr.ie([p], sites)
                    cnt[kind][c, r] += 1
    ie = {k: np.divide(acc[k], cnt[k], out=np.zeros_like(acc[k]), where=cnt[k] > 0) for k in KINDS}
    np.savez(os.path.join(args.out_dir, "window_trace.npz"), n_facts=len(exs),
             **{f"{k}_ie": ie[k] for k in KINDS}, **{f"{k}_counts": cnt[k] for k in KINDS})
    plots.role_curves({k: {r: ie[k][:, i] for i, r in enumerate(roles)} for k in KINDS},
                      os.path.join(args.out_dir, "window_trace.png"),
                      f"Window tracing (w={args.window}, n={len(exs)})", "Layer (window centre)")


# ── Fig. 3 / Fig. 8: single-layer restoration ─────────────────────────────

def cmd_layerwise(dlm, exs, args):
    n = dlm.n_layers
    raw = {k: np.zeros((n, len(exs))) for k in KINDS}
    for i, ex in enumerate(tqdm(exs, desc=f"layerwise ({args.restore})")):
        tr = Tracer(dlm, ex)
        pos = list(range(*ex.spans["subject"])) if args.restore == "subject" else [ex.readout]
        for kind in KINDS:
            for l in range(n):
                raw[kind][l, i] = tr.ie(pos, [(kind, l)])
    tag = f"layerwise_{args.restore}"
    np.savez(os.path.join(args.out_dir, f"{tag}.npz"), **{f"{k}_raw": raw[k] for k in KINDS})
    sem = lambda a: a.std(1) / np.sqrt(a.shape[1])
    plots.layer_curves({k: (raw[k].mean(1), sem(raw[k])) for k in KINDS},
                       os.path.join(args.out_dir, f"{tag}.png"),
                       f"Single-layer restoration at {args.restore} (n={len(exs)})")
    groups = {f"L{l}": {k: (raw[k][l].mean(), sem(raw[k])[l]) for k in ("attn", "mlp")}
              for a, b in (args.early, args.late) for l in range(a, min(b, n))}
    plots.grouped_bars(groups, os.path.join(args.out_dir, f"{tag}_attn_vs_mlp.png"),
                       "Single-layer effect inside the early and late peaks")


# ── Fig. 5 / 6 / 7: restoration strategies ────────────────────────────────

def strategies(args, n):
    E, Lt = tuple(args.early), tuple(args.late)
    if args.cmd == "decompose":
        return {"": {
            "early block 0-8": ({"block": [E]}, {}),
            "early attn 0-8": ({"attn": [E]}, {}),
            "early MLP 0-8": ({"mlp": [E]}, {}),
            "L0 attn": ({"attn": [(0, 1)]}, {}),
            "L0 MLP": ({"mlp": [(0, 1)]}, {}),
            "MLP 1-8": ({"mlp": [(1, E[1])]}, {}),
            "attn 1-8": ({"attn": [(1, E[1])]}, {}),
            "L0 attn + MLP 1-8": ({"attn": [(0, 1)], "mlp": [(1, E[1])]}, {}),
        }}
    if args.cmd == "peaks":
        return {k: {"early only": ({k: [E]}, {}), "late only": ({k: [Lt]}, {}),
                    "both peaks": ({k: [E, Lt]}, {}), "all layers": ({k: [(0, n)]}, {})}
                for k in KINDS}
    return {k: {"late only": ({k: [Lt]}, {}), "late + block early": ({k: [Lt]}, {k: [E]}),
                "early only": ({k: [E]}, {}), "early + block late": ({k: [E]}, {k: [Lt]})}
            for k in KINDS}


def cmd_strategies(dlm, exs, args):
    strats = strategies(args, dlm.n_layers)
    vals = {g: {s: [] for s in ss} for g, ss in strats.items()}
    for ex in tqdm(exs, desc=args.cmd):
        tr = Tracer(dlm, ex)
        pos = list(range(*ex.spans["subject"]))
        for g, ss in strats.items():
            for s, (restore, block) in ss.items():
                vals[g][s].append(tr.ie(pos, expand(restore), expand(block)))
    summary = {g: {s: mean_sem(v) for s, v in ss.items()} for g, ss in vals.items()}
    save_json({"n_facts": len(exs), "summary": summary}, os.path.join(args.out_dir, f"{args.cmd}.json"))
    # bars grouped by strategy, one bar per sub-module
    groups = {s: {g or "IE": summary[g][s] for g in summary} for s in next(iter(summary.values()))}
    plots.grouped_bars(groups, os.path.join(args.out_dir, f"{args.cmd}.png"),
                       f"{args.cmd} (n={len(exs)})")


# ── Table 1: layer-0 attention surgery ────────────────────────────────────

def cmd_surgery(dlm, exs, args):
    exs = exs[:args.max_facts] if args.max_facts > 0 else exs
    vals = {m: [] for m in MODES}
    for ex in tqdm(exs, desc="L0 surgery"):
        for m in MODES:
            vals[m].append(surgery_ie(dlm, ex, m, args.layer))
    summary = {m: mean_sem(v) for m, v in vals.items()}
    ref = summary["none"][0]
    for m, (mu, se) in summary.items():
        print(f"  {m:<20s} IE={mu:+.3f} ± {se:.3f}   {100 * mu / ref:5.1f}% of full L{args.layer} attn")
    save_json({"n_facts": len(exs), "layer": args.layer,
               "summary": {m: {"mean": mu, "sem": se, "frac_of_full": mu / ref}
                           for m, (mu, se) in summary.items()}},
              os.path.join(args.out_dir, "surgery.json"))


# ── Fig. 9 / 10: per-position trace aligned by token role ──────────────────

def cmd_role_trace(dlm, exs, args):
    n = dlm.n_layers
    clip = tuple(args.clip) if args.clip else None
    mats = []
    for ex in tqdm(exs, desc=f"role trace ({args.side})"):
        tr = Tracer(dlm, ex)
        n_pos = ex.readout + 1 if args.side == "object" else len(ex.clean)
        m = {k: np.zeros((n, n_pos)) for k in KINDS}
        for kind, w in (("block", 1), ("attn", args.window), ("mlp", args.window)):
            for l in range(n):
                sites = [(kind, x) for x in window(l, w, n)]
                for p in range(n_pos):
                    m[kind][l, p] = tr.ie([p], sites, clip=clip)
        mats.append(m)
    roles = (["prefix", "subject", "relation", "mask"] if args.side == "object"
             else ["prefix", "subject", "relation", "object"])
    grid, labels, cols = align(exs, mats, roles)
    name = {"subject": "subject" if args.side == "object" else "subject [MASK]",
            "mask": "[MASK]", "prefix": "prefix", "relation": "relation", "object": "object"}
    curves = {k: {name[r]: (grid[k][:, cols[r]].mean(1) if cols[r] else np.zeros(n))
                  for r in roles} for k in KINDS}
    tag = f"role_trace_{args.side}"
    np.savez(os.path.join(args.out_dir, f"{tag}.npz"), labels=np.array(labels), n=len(exs),
             **{f"{k}_ie": grid[k] for k in KINDS})
    title = f"{dlm.arch} {args.side}-side trace (n={len(exs)}; block w=1, attn/MLP w={args.window})"
    plots.heatmaps(grid, labels, os.path.join(args.out_dir, f"{tag}_heatmap.png"), title)
    plots.role_curves(curves, os.path.join(args.out_dir, f"{tag}_1d.png"), title)


COMMANDS = {"window": cmd_window, "layerwise": cmd_layerwise, "decompose": cmd_strategies,
            "peaks": cmd_strategies, "cross_peak": cmd_strategies, "surgery": cmd_surgery,
            "role_trace": cmd_role_trace}
# per-command defaults reproducing the paper runs
DEFAULTS = {
    "window": dict(n_facts=1000, max_tokens=0),
    "layerwise": dict(n_facts=3000, max_tokens=42),
    "decompose": dict(n_facts=1000, max_tokens=42),
    "peaks": dict(n_facts=3000, max_tokens=42),
    "cross_peak": dict(n_facts=3000, max_tokens=42),
    "surgery": dict(n_facts=500, max_tokens=42),
    "role_trace": dict(n_facts=2000, max_tokens=0),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("cmd", choices=list(COMMANDS))
    ap.add_argument("--model", default="llada")
    ap.add_argument("--data", default="data/counterfact.json")
    ap.add_argument("--n_facts", type=int, default=None)
    ap.add_argument("--max_pass", type=int, default=None, help="stop after this many facts pass")
    ap.add_argument("--min_clean", type=float, default=0.1)
    ap.add_argument("--min_effect", type=float, default=0.01)
    ap.add_argument("--max_tokens", type=int, default=None,
                    help="drop facts whose prompt+object is longer (0 = no limit)")
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--early", type=int, nargs=2, default=[0, 9], help="early peak [start, end)")
    ap.add_argument("--late", type=int, nargs=2, default=[18, 26], help="late peak [start, end)")
    ap.add_argument("--restore", default="subject", choices=["subject", "mask"])
    ap.add_argument("--side", default="object", choices=["object", "subject"])
    ap.add_argument("--clip", type=float, nargs=2, default=None, help="clip IE, e.g. 0 1.5")
    ap.add_argument("--layer", type=int, default=0, help="surgery layer")
    ap.add_argument("--max_facts", type=int, default=80, help="surgery: first N facts")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    for k, v in DEFAULTS[args.cmd].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    args.max_tokens = args.max_tokens or None

    dlm = load_dlm(args.model, args.device)
    args.out_dir = args.out_dir or os.path.join("results", "mechanism", dlm.arch)
    os.makedirs(args.out_dir, exist_ok=True)
    side = args.side if args.cmd == "role_trace" else "object"
    exs = prepare_facts(dlm, args.data, args.n_facts, side, args.max_pass,
                        max_tokens=args.max_tokens, min_clean=args.min_clean,
                        min_effect=args.min_effect)
    COMMANDS[args.cmd](dlm, exs, args)


if __name__ == "__main__":
    main()
