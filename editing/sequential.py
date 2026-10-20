"""Stability under sequential editing (paper App. D.5, Fig. 11).

ROME edits are applied one after another without restoring the weights; at each
checkpoint T all edits applied so far are re-evaluated on CounterFact.
Arms: Single-Binary (templates, both directions) vs Multi-Binary (+ relation views).

    python -m editing.sequential --data data/counterfact.json --model llada --layer 7 \
        --cov_dir covariance_cache --out_dir results/sequential
    python -m editing.sequential --plot results/sequential/*.json
"""

import argparse
import json
import os
import random

from tqdm import tqdm

from editing.editor import EditConfig, MultiViewEditor, restore, snapshot
from editing.evaluate import counterfact_post, counterfact_pre
from util.covariance import load_covariance
from util.data import load_counterfact
from util.models import load_dlm

METRICS = ["reliability", "paraphrase", "neighborhood", "locality"]
ARMS = {"single": "Single-Binary", "multi": "Multi-Binary"}


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def run_arm(dlm, seq, pre, cfg, cov, checkpoints, arm):
    editor = MultiViewEditor(dlm, cfg, cov)
    snap = snapshot(dlm, cfg.layers)
    applied, curve = [], []
    for t, rec in enumerate(tqdm(seq, desc=arm), 1):
        if editor.edit(rec, "counterfact") is not None:
            applied.append(t - 1)
        if t in checkpoints:
            scores = [counterfact_post(dlm, seq[i], pre[i], {}) for i in applied]
            curve.append({"T": t, "n_applied": len(applied),
                          **{m: mean(s[m] for s in scores) for m in METRICS}})
            print(f"  [{arm}] T={t}: " + "  ".join(f"{m}={curve[-1][m]:.3f}" for m in METRICS
                                                    if curve[-1][m] is not None))
    restore(dlm, snap)
    return curve


def plot(paths, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(zip(METRICS, ["tab:blue", "tab:orange", "tab:green", "tab:red"]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for p in paths:
        with open(p, encoding="utf-8") as f:
            res = json.load(f)
        style = "o-" if res["arm"] == "multi" else "^--"
        for m in METRICS:
            xs = [c["T"] for c in res["curve"] if c[m] is not None]
            ys = [c[m] for c in res["curve"] if c[m] is not None]
            ax.plot(xs, ys, style, color=colors[m], label=f"{ARMS[res['arm']]} · {m}")
    ax.set_xscale("log")
    ax.set_xlabel("T (cumulative sequential edits)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"saved -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=None)
    ap.add_argument("--model", default="llada")
    ap.add_argument("--layer", type=int, default=7)
    ap.add_argument("--arms", nargs="+", default=["single", "multi"], choices=list(ARMS))
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[1, 10, 25, 50, 100])
    ap.add_argument("--seed", type=int, default=0, help="edit order")
    ap.add_argument("--n_holdout", type=int, default=50,
                    help="cases removed from the end of the pool before shuffling")
    ap.add_argument("--cov_dir", default="")
    ap.add_argument("--steps", type=int, default=130)
    ap.add_argument("--out_dir", default="results/sequential")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--plot", nargs="+", default=None, help="only plot existing result JSONs")
    args = ap.parse_args()

    if args.plot:
        plot(args.plot, os.path.join(os.path.dirname(args.plot[0]), "sequential.png"))
        return

    dlm = load_dlm(args.model, args.device)
    data = load_counterfact(args.data)
    if args.n_holdout > 0:
        data = data[:-args.n_holdout]
    order = list(range(len(data)))
    random.Random(args.seed).shuffle(order)
    checkpoints = sorted(set(args.checkpoints))
    seq = [data[i] for i in order[:checkpoints[-1]]]
    pre = [counterfact_pre(dlm, r, {}) for r in tqdm(seq, desc="pre-edit")]
    cov = load_covariance(args.cov_dir, dlm.model_path, [args.layer])

    os.makedirs(args.out_dir, exist_ok=True)
    paths = []
    for arm in args.arms:
        cfg = EditConfig(layers=[args.layer], steps=args.steps, direction="both",
                         templates="full", relation=(arm == "multi"))
        curve = run_arm(dlm, seq, pre, cfg, cov, checkpoints, arm)
        path = os.path.join(args.out_dir, f"sequential_{dlm.arch}_{arm}_s{args.seed}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"arm": arm, "config": vars(args), "curve": curve}, f, indent=1)
        paths.append(path)
    plot(paths, os.path.join(args.out_dir, f"sequential_{dlm.arch}.png"))


if __name__ == "__main__":
    main()
