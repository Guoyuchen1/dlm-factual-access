"""Result files: {"config", "metrics", "summary", "per_sample"} JSON, shard merging.

Usage (merge the per-worker files of one run and print the summary):
    python -m util.results results/cf_llada_multiview_w*.json --out results/cf_llada_multiview.json
"""

import argparse
import glob
import json
import os


def summarize(records, keys):
    """Mean of each metric over the records where it is defined, plus the count."""
    out = {}
    for k in keys:
        vals = [r[k] for r in records if isinstance(r.get(k), (int, float))]
        out[k] = {"mean": sum(vals) / len(vals) if vals else None, "n": len(vals)}
    return out


def print_summary(summary, title=""):
    if title:
        print(f"\n== {title} ==")
    for k, v in summary.items():
        mean = "   n/a" if v["mean"] is None else f"{100 * v['mean']:6.2f}"
        print(f"  {k:<24s} {mean}   (n={v['n']})")


def save(path, config, keys, records):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    summary = summarize(records, keys)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"config": config, "metrics": keys, "summary": summary,
                   "per_sample": records}, f, indent=1, ensure_ascii=False)
    print_summary(summary, os.path.basename(path))
    print(f"saved -> {path}")


def merge(paths, out=None):
    config, keys, records, seen = None, None, [], set()
    for p in sorted(paths):
        with open(p, encoding="utf-8") as f:
            obj = json.load(f)
        config = config or obj["config"]
        keys = keys or obj["metrics"]
        for r in obj["per_sample"]:
            cid = r.get("case_id")
            if cid in seen:
                continue
            seen.add(cid)
            records.append(r)
        print(f"  {p}: {len(obj['per_sample'])} samples")
    if out:
        save(out, config, keys, records)
    else:
        print_summary(summarize(records, keys), f"merged {len(records)} samples")
    return records


def main():
    ap = argparse.ArgumentParser(description="Merge shard result files and print the summary.")
    ap.add_argument("files", nargs="+", help="result JSONs or glob patterns")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    paths = sorted({p for pat in args.files for p in glob.glob(pat)})
    merge(paths, args.out)


if __name__ == "__main__":
    main()
