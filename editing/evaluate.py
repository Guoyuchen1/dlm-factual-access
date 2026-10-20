"""Evaluation for CounterFact, BAKE and QAEdit (paper §3.2, App. D.1).

CounterFact / BAKE use the ROME forced-choice criterion on the first token at a
[MASK] slot: o_new must outrank o_true (or "yes" must outrank "no").
QAEdit decodes free-form answers with the LLaDA semi-autoregressive sampler and
stores the generations; EM and containment ("cover") are computed locally.
"""

import math
import re
import string

import torch
import torch.nn.functional as F

from util.tokens import encode, encode_target, first_token_id

# ── primitives ─────────────────────────────────────────────────────────────


@torch.no_grad()
def mask_probs(dlm, prompt, n_mask=1):
    """Softmax at the first of ``n_mask`` [MASK] slots appended to ``prompt``."""
    ids = encode(dlm.tokenizer, prompt) if prompt else []
    if not ids or n_mask <= 0:
        return None
    logits = dlm.logits(ids + [dlm.mask_id] * n_mask)
    return F.softmax(logits[0, len(ids)].float(), dim=-1)


def forced_choice(dlm, prompts, win, lose, n_mask=1):
    """Fraction of prompts with log P(win) > log P(lose) (first tokens); None if undefined."""
    if not win or not lose:
        return None
    w, l = first_token_id(dlm.tokenizer, win), first_token_id(dlm.tokenizer, lose)
    if w is None or l is None:
        return None
    vals = []
    for p in prompts or []:
        probs = mask_probs(dlm, p, n_mask)
        if probs is not None:
            vals.append(int(math.log(probs[w].item() + 1e-10) > math.log(probs[l].item() + 1e-10)))
    return sum(vals) / len(vals) if vals else None


def top1(dlm, prompt, n_mask=1):
    probs = mask_probs(dlm, prompt, n_mask)
    return None if probs is None else int(probs.argmax())


@torch.no_grad()
def judge(dlm, prompt):
    """BAKE reverse-judge: P(yes) > P(no) on 'Answer yes or no: … The answer is [MASK] .'"""
    if not prompt:
        return None
    tok = dlm.tokenizer
    yes, no = first_token_id(tok, "yes"), first_token_id(tok, "no")
    ids = encode(tok, "Answer yes or no: " + prompt + " The answer is")
    lp = F.log_softmax(dlm.logits(ids + [dlm.mask_id] + encode(tok, "."))[0, len(ids)].float(), -1)
    return int(lp[yes].item() > lp[no].item())


# ── CounterFact ────────────────────────────────────────────────────────────

def counterfact_pre(dlm, rec, opts):
    return {"loc_top1": [top1(dlm, p) for p in rec["neighborhood_prompts"] if p]}


def counterfact_post(dlm, rec, pre, opts):
    tn, tt = rec["target_new"], rec["target_true"]
    neigh = [p for p in rec["neighborhood_prompts"] if p]
    agree = [int(top1(dlm, p) == t) for p, t in zip(neigh, pre["loc_top1"]) if t is not None]
    return {
        "reliability": forced_choice(dlm, [rec["prompt"]], tn, tt),
        "paraphrase": forced_choice(dlm, rec["paraphrase_prompts"], tn, tt),
        "neighborhood": forced_choice(dlm, neigh, tt, tn),
        "locality": sum(agree) / len(agree) if agree else None,
    }


# ── BAKE ───────────────────────────────────────────────────────────────────

def bake_post(dlm, rec, pre, opts):
    tn, tt = rec["target_new"], rec["target_true"]
    ans = rec.get("reverse_qa_ans")
    n_mask = 1
    if opts.get("rqa_masks", "multi") == "multi" and ans:
        n_mask = len(encode_target(dlm.tokenizer, ans))
    return {
        "reliability": forced_choice(dlm, [rec["prompt"]], tn, tt),
        "paraphrase": forced_choice(dlm, [rec["rephrase"]] if rec.get("rephrase") else [], tn, tt),
        "reverse_qa": (forced_choice(dlm, [rec["reverse_qa_prompt"]], ans, rec.get("reverse_qa_true"),
                                     n_mask) if rec.get("reverse_qa_prompt") and n_mask else None),
        "reverse_judge": judge(dlm, rec.get("reverse_judge_prompt")),
    }


# ── QAEdit: free-form generation ───────────────────────────────────────────

QA_INSTRUCTION = "Please answer the question:\n\nQ: {question}\nA:"
CONTEXTS = {"inst": lambda q: QA_INSTRUCTION.format(question=q), "q": lambda q: q}


def normalize_answer(s):
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


@torch.no_grad()
def diffusion_generate(dlm, prompt_ids, gen_length=24, steps=24, block_length=24,
                       temperature=0.0, remasking="low_confidence"):
    """LLaDA's semi-autoregressive low-confidence remasking sampler (used for both models)."""
    mask_id, device = dlm.mask_id, dlm.device
    plen = len(prompt_ids)
    x = torch.full((1, plen + gen_length), mask_id, dtype=torch.long, device=device)
    x[0, :plen] = torch.tensor(prompt_ids, device=device)
    if gen_length % block_length:
        block_length = gen_length
    n_blocks = max(1, gen_length // block_length)
    steps_per_block = max(1, steps // n_blocks)
    for b in range(n_blocks):
        b0, b1 = plen + b * block_length, plen + (b + 1) * block_length
        n_masked = int((x[0, b0:b1] == mask_id).sum())
        schedule = [n_masked // steps_per_block + (1 if i < n_masked % steps_per_block else 0)
                    for i in range(steps_per_block)]
        for i in range(steps_per_block):
            is_mask = x == mask_id
            if not is_mask.any():
                break
            logits = dlm.logits(x)
            noisy = logits
            if temperature > 0:                  # Gumbel-max sampling
                noise = torch.rand_like(logits, dtype=torch.float64)
                noisy = logits.to(torch.float64).exp() / (-torch.log(noise)) ** temperature
            x0 = noisy.argmax(-1)
            if remasking == "low_confidence":
                conf = F.softmax(logits.to(torch.float64), -1).gather(-1, x0.unsqueeze(-1)).squeeze(-1)
            else:
                conf = torch.rand_like(x0, dtype=torch.float64)
            conf[:, b1:] = -float("inf")
            x0 = torch.where(is_mask, x0, x)
            conf = torch.where(is_mask, conf, torch.full_like(conf, -float("inf")))
            if schedule[i] > 0:
                idx = torch.topk(conf[0], k=schedule[i]).indices
                x[0, idx] = x0[0, idx]
    return x[0, plen:].tolist()


_ABBREVS = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "prof", "vs", "etc", "no", "e.g", "i.e",
            "u.s", "u.k"}


def truncate_at_stop(text):
    """First answer line, cut at the first real sentence-final period."""
    text = re.sub(r"^[\s\.\-–—:]+", "", (text or "").strip())
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return ""
    line = lines[0] + (" " + lines[1] if lines[0].endswith(":") and len(lines) > 1 else "")
    for m in re.finditer(r"\.(?=\s|$)", line):
        j = m.start() - 1
        while j >= 0 and (line[j].isalnum() or line[j] == "."):
            j -= 1
        prev = line[j + 1:m.start()].lower()
        if (len(prev) == 1 and prev.isalpha()) or prev in _ABBREVS:
            continue
        return line[:m.start()].strip()
    return line.strip()


def generate_answer(dlm, question, context, gen):
    if not question:
        return ""
    ids = encode(dlm.tokenizer, CONTEXTS[context](question))
    out = diffusion_generate(dlm, ids, **gen)
    return truncate_at_stop(dlm.tokenizer.decode(out, skip_special_tokens=True))


def answer_scores(answer, gold):
    if not answer or not gold:
        return {"em": 0, "cover": 0}
    a, g = normalize_answer(answer), normalize_answer(gold)
    return {"em": int(a == g), "cover": int(g in a)}


@torch.no_grad()
def teacher_forced(dlm, question, target, max_tok=24):
    """Fraction of target tokens recovered left-to-right under teacher forcing."""
    p, t = encode(dlm.tokenizer, question or ""), encode_target(dlm.tokenizer, target)[:max_tok]
    if not p or not t:
        return None
    hits = 0
    for k in range(len(t)):
        logits = dlm.logits(p + t[:k] + [dlm.mask_id] * (len(t) - k))
        hits += int(logits[0, len(p) + k].argmax().item() == t[k])
    return hits / len(t)


def _questions(rec, opts):
    qs = [("rel", rec["prompt"], rec["target_new"])]
    if rec.get("rephrase"):
        qs.append(("gen", rec["rephrase"], rec["target_new"]))
    if opts.get("reverse_eval") and rec.get("reverse_question") and rec.get("subject"):
        qs.append(("rev", rec["reverse_question"], rec["subject"]))
    return qs


def qaedit_pre(dlm, rec, opts):
    gen, ctxs = opts["gen"], opts["contexts"]
    loc = [lp["loc"] for lp in rec["locality"][:opts.get("n_locality", 1)]]
    pre = {"loc_top1": [top1(dlm, q) for q in loc],
           "loc_gen": {c: [generate_answer(dlm, q, c, gen) for q in loc] for c in ctxs}}
    if opts.get("record_pre", True):
        for split, q, gold in _questions(rec, opts):
            for c in ctxs:
                ans = generate_answer(dlm, q, c, gen)
                pre[f"{split}_{c}_gen_pre"] = ans
                pre.update({f"{split}_{c}_{k}_pre": v for k, v in answer_scores(ans, gold).items()})
    return pre


def qaedit_post(dlm, rec, pre, opts):
    gen, ctxs = opts["gen"], opts["contexts"]
    out = {k: v for k, v in pre.items() if k.endswith("_pre")}
    for split, q, gold in _questions(rec, opts):
        out[f"{split}_tf"] = teacher_forced(dlm, q, gold)
        for c in ctxs:
            ans = generate_answer(dlm, q, c, gen)
            out[f"{split}_{c}_gen"] = ans
            out.update({f"{split}_{c}_{k}": v for k, v in answer_scores(ans, gold).items()})
    loc = [lp["loc"] for lp in rec["locality"][:opts.get("n_locality", 1)]]
    syn = [int(t is not None and top1(dlm, q) == t) for q, t in zip(loc, pre["loc_top1"])]
    out["loc_tf"] = sum(syn) / len(syn) if syn else None
    for c in ctxs:
        same = [int(normalize_answer(generate_answer(dlm, q, c, gen)) == normalize_answer(a))
                for q, a in zip(loc, pre["loc_gen"][c])]
        out[f"loc_{c}"] = sum(same) / len(same) if same else None
    out.update({"question": rec["prompt"], "rephrase": rec.get("rephrase"),
                "statement": rec.get("statement"), "target": rec["target_new"]})
    return out


# ── registry ───────────────────────────────────────────────────────────────

BENCHMARKS = {
    "counterfact": (counterfact_pre, counterfact_post,
                    ["reliability", "paraphrase", "neighborhood", "locality"]),
    "bake": (lambda *a: {}, bake_post,
             ["reliability", "paraphrase", "reverse_qa", "reverse_judge"]),
    "qaedit": (qaedit_pre, qaedit_post, None),       # headline keys depend on contexts
}


def headline_keys(benchmark, opts):
    keys = BENCHMARKS[benchmark][2]
    if keys is not None:
        return keys
    keys = []
    for split in ("rel", "gen") + (("rev",) if opts.get("reverse_eval") else ()):
        keys.append(f"{split}_tf")
        for c in opts["contexts"]:
            keys += [f"{split}_{c}_em", f"{split}_{c}_cover"]
    return keys + ["loc_tf"] + [f"loc_{c}" for c in opts["contexts"]]
