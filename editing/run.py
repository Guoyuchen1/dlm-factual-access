"""Edit and evaluate on CounterFact, BAKE or QAEdit (paper §3.2).

Each case is edited from the original weights, evaluated, and restored.

    # Multi-View (binary) on BAKE, matched 14-view budget, MEMIT over layers 5-7
    python -m editing.run --benchmark bake --data data/BAKE_qa.json --model llada \
        --method multiview --direction both --relation_views --templates reduced8 \
        --cov_dir covariance_cache --out results/bake_llada_multi_binary.json

Methods: ``multiview`` (our editor; ``--relation_views`` off = Single-View),
``ft`` (FT+L baseline) and ``none`` (unedited model).
See scripts/editing.sh for the exact configuration of every table row.
"""

import argparse
import os
import time

from tqdm import tqdm

from editing.editor import EditConfig, MultiViewEditor, restore, snapshot
from editing.evaluate import BENCHMARKS, headline_keys
from editing.ft import FTConfig, FTEditor
from util.covariance import load_covariance
from util.data import load_benchmark, shard
from util.models import load_dlm
from util.results import save


def benchmark_defaults(args, arch):
    """Fill unset options with the values used for the paper runs."""
    qa, ft = args.benchmark == "qaedit", args.method == "ft"
    d = {
        "layers": [22] if ft else [5, 6, 7],
        "steps": 120 if qa else 130,
        "clamp": 4.0 if (qa and arch == "llada") else 3.0,
        "templates": "prefix" if qa else "full",
        "ft_steps": 25 if args.benchmark == "counterfact" else 80,
        "ft_converge": 0.05 if args.benchmark == "counterfact" else 0.02,
        "gen_length": 24 if arch == "llada" else 12,
    }
    for k, v in d.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    args.gen_steps = args.gen_steps or args.gen_length
    args.block_length = args.block_length or args.gen_length


def build_editor(args, dlm):
    if args.method == "none":
        return None
    if args.method == "ft":
        cfg = FTConfig(layers=args.layers, lr=args.ft_lr, steps=args.ft_steps,
                       converge=args.ft_converge, norm_constraint=args.ft_norm,
                       objective=args.ft_objective, direction=args.direction, seed=args.seed)
        return FTEditor(dlm, cfg, args.verbose)
    if args.algo == "rome" and len(args.layers) != 1:
        raise SystemExit("--algo rome edits exactly one layer, e.g. --layers 7")
    cfg = EditConfig(layers=args.layers, lr=args.lr, steps=args.steps, converge=args.converge,
                     weight_decay=args.weight_decay, clamp=args.clamp,
                     subject_token=args.subject_token, templates=args.templates,
                     relation=args.relation_views, rel_ratios=tuple(args.rel_ratios),
                     rel_n=args.rel_n, rel_scope=args.rel_scope, direction=args.direction,
                     seed=args.seed, kl_factor=args.kl_factor, kl_masks=args.kl_masks,
                     append_views=args.append_views, partial_reveal=args.partial_reveal,
                     cov_lambda=args.cov_lambda)
    cov = load_covariance(args.cov_dir, dlm.model_path, args.layers)
    return MultiViewEditor(dlm, cfg, cov, args.verbose)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_argument_group("data / model")
    g.add_argument("--benchmark", required=True, choices=["counterfact", "bake", "qaedit"])
    g.add_argument("--data", required=True)
    g.add_argument("--model", default="llada", help="llada | dream | HF path")
    g.add_argument("--mask_id", type=int, default=None)
    g.add_argument("--n_samples", type=int, default=-1, help="first N cases (-1 = all)")
    g.add_argument("--n_workers", type=int, default=1)
    g.add_argument("--worker_id", type=int, default=0)
    g.add_argument("--device", default="cuda:0")
    g.add_argument("--out", default=None)
    g.add_argument("--verbose", action="store_true")

    g = ap.add_argument_group("editor")
    g.add_argument("--method", default="multiview", choices=["multiview", "ft", "none"])
    g.add_argument("--algo", default="memit", choices=["memit", "rome"])
    g.add_argument("--layers", type=int, nargs="+", default=None,
                   help="edit layers (default 5 6 7; FT: 22). z* is fitted at the last one")
    g.add_argument("--direction", default="both", choices=["fwd", "rev", "both"])
    g.add_argument("--templates", default=None, choices=["full", "reduced8", "prefix", "none"])
    g.add_argument("--relation_views", action="store_true", help="Multi-View: add V_rel")
    g.add_argument("--rel_ratios", type=float, nargs="+", default=[0.4, 0.7])
    g.add_argument("--rel_n", type=int, default=3)
    g.add_argument("--rel_scope", default="both", choices=["both", "fwd", "rev"])
    g.add_argument("--subject_token", default="last", choices=["first", "mean", "last"])
    g.add_argument("--steps", type=int, default=None)
    g.add_argument("--lr", type=float, default=5e-2)
    g.add_argument("--converge", type=float, default=0.09)
    g.add_argument("--weight_decay", type=float, default=0.5)
    g.add_argument("--clamp", type=float, default=None)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--kl_factor", type=float, default=0.0)
    g.add_argument("--kl_masks", type=int, default=8)
    g.add_argument("--append_views", type=int, default=0,
                   help="QAEdit: decoding-state views (question + [MASK]*N) over the first N templates")
    g.add_argument("--partial_reveal", action="store_true",
                   help="QAEdit: reveal k = step %% N target tokens in the appended views")
    g.add_argument("--cov_dir", default="", help="key covariance cache (empty = no whitening)")
    g.add_argument("--cov_lambda", type=float, default=0.0)

    g = ap.add_argument_group("FT+L")
    g.add_argument("--ft_lr", type=float, default=5e-4)
    g.add_argument("--ft_steps", type=int, default=None)
    g.add_argument("--ft_converge", type=float, default=None)
    g.add_argument("--ft_norm", type=float, default=5e-4)
    g.add_argument("--ft_objective", default="elbo", choices=["elbo", "full", "first"])

    g = ap.add_argument_group("evaluation")
    g.add_argument("--rqa_masks", default="multi", choices=["multi", "single"],
                   help="BAKE reverse-QA: one [MASK] per subject token, or a single one")
    g.add_argument("--contexts", nargs="+", default=["inst"], choices=["inst", "q"],
                   help="QAEdit prompt: instruction wrapper and/or bare question")
    g.add_argument("--gen_length", type=int, default=None)
    g.add_argument("--gen_steps", type=int, default=None)
    g.add_argument("--block_length", type=int, default=None)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--n_locality", type=int, default=1)
    g.add_argument("--reverse_eval", action="store_true", help="QAEdit: also ask reverse_question")
    g.add_argument("--no_record_pre", action="store_true", help="QAEdit: skip pre-edit generations")
    args = ap.parse_args()

    dlm = load_dlm(args.model, args.device, mask_id=args.mask_id)
    benchmark_defaults(args, dlm.arch)
    data = shard(load_benchmark(args.benchmark, args.data, args.n_samples),
                 args.n_workers, args.worker_id)
    editor = build_editor(args, dlm)
    opts = {"rqa_masks": args.rqa_masks, "contexts": args.contexts,
            "n_locality": args.n_locality, "reverse_eval": args.reverse_eval,
            "record_pre": not args.no_record_pre,
            "gen": dict(gen_length=args.gen_length, steps=args.gen_steps,
                        block_length=args.block_length, temperature=args.temperature)}
    pre_fn, post_fn, _ = BENCHMARKS[args.benchmark]
    keys = headline_keys(args.benchmark, opts)

    records, skipped, t0 = [], 0, time.time()
    for rec in tqdm(data, desc=f"{args.benchmark}/{args.method}"):
        snap = snapshot(dlm, editor.layers) if editor else None
        pre = pre_fn(dlm, rec, opts)
        info = editor.edit(rec, args.benchmark) if editor else {}
        if info is None:
            restore(dlm, snap)
            skipped += 1
            continue
        metrics = post_fn(dlm, rec, pre, opts)
        if snap:
            restore(dlm, snap)
        records.append({"case_id": rec["case_id"], "subject": rec.get("subject"), **metrics,
                        **info})
    print(f"{len(records)} edited, {skipped} skipped, {time.time() - t0:.0f}s")

    out = args.out or os.path.join(
        "results", f"{args.benchmark}_{dlm.arch}_{args.method}.json")
    if args.n_workers > 1:
        root, ext = os.path.splitext(out)
        out = f"{root}_w{args.worker_id}of{args.n_workers}{ext}"
    save(out, {**vars(args), "model_path": dlm.model_path}, keys, records)


if __name__ == "__main__":
    main()
