"""Dataset loaders. Every loader returns a list of flat dict records."""

import json


def load_counterfact(path, n=-1):
    """CounterFact (``counterfact.json``): first ``n`` cases in file order."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if n > 0:
        raw = raw[:n]
    data = []
    for item in raw:
        rr = item["requested_rewrite"]
        subject = rr["subject"]
        data.append({
            "case_id": item.get("case_id", len(data)),
            "subject": subject,
            "prompt": rr["prompt"].format(subject),
            "target_new": rr["target_new"]["str"],
            "target_true": rr["target_true"]["str"],
            "paraphrase_prompts": item.get("paraphrase_prompts") or [],
            "neighborhood_prompts": item.get("neighborhood_prompts") or [],
        })
    return data


def load_bake(path, n=-1):
    """BAKE (``BAKE_qa.json``): CounterFact-style rewrites plus reverse QA / judge probes."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if n > 0:
        raw = raw[:n]
    data = []
    for item in raw:
        rr = item["requested_rewrite"]
        subject = rr["subject"]
        para = item.get("paraphrase_prompts") or []
        rqa = item.get("reverse_qa") or {}
        rjudge = item.get("reverse_judge") or {}
        data.append({
            "case_id": item.get("case_id", len(data)),
            "subject": subject,
            "prompt": rr["prompt"].replace("{}", subject),
            "target_new": rr["target_new"]["str"],
            "target_true": rr["target_true"]["str"],
            "paraphrase_prompts": para,
            "rephrase": para[0] if para else None,
            "neighborhood_prompts": item.get("neighborhood_prompts") or [],
            "reverse_qa_prompt": rqa.get("prompt"),
            "reverse_qa_ans": (rqa.get("target_new") or {}).get("str"),
            "reverse_qa_true": (rqa.get("target_true") or {}).get("str"),
            "reverse_judge_prompt": rjudge.get("prompt"),
        })
    return data


def load_qaedit(path, n=-1):
    """QAEdit augmented with a declarative ``statement`` and a ``reverse_question`` (JSONL)."""
    data = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            it = json.loads(line)
            data.append({
                "case_id": it.get("_index", len(data)),
                "source": it.get("Source"),
                "subject": it.get("subject", "") or "",
                "prompt": it["prompt"],
                "target_new": it["target"],
                "rephrase": it.get("rephrase"),
                "locality": it.get("locality") or [],
                "statement": it.get("statement", "") or "",
                "reverse_question": it.get("reverse_question", "") or "",
            })
            if 0 < n <= len(data):
                break
    return data


LOADERS = {"counterfact": load_counterfact, "bake": load_bake, "qaedit": load_qaedit}


def load_benchmark(name, path, n=-1):
    return LOADERS[name](path, n)


def shard(data, n_workers=1, worker_id=0):
    """Strided sharding used by all multi-GPU runs (``data[worker_id::n_workers]``)."""
    return data[worker_id::n_workers] if n_workers > 1 else data
