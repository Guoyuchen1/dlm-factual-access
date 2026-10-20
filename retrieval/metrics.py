"""Evidence-budget metrics with exact random-tie expectations, and cluster statistics.

Scores are rounded to 6 decimals and ties are broken uniformly at random (in
expectation). Single-entity queries report recall@B; two-entity queries report
all@B (both gold cards within B retrieved cards).
"""

import hashlib

import numpy as np

from retrieval.common import SEED_FILM, SEED_STATS

BUDGETS = [1, 2, 4, 10]
NAMES = [f"{m}@{b}" for b in BUDGETS for m in ("recall", "all")] + ["ndcg@10"]
LAYOUTS = ("single", "adjacent", "crossed")
DEC = 6


def ranked_metrics(rank, gold):
    gold = set(gold)
    hit = np.array([x in gold for x in rank], dtype=float)
    vals = []
    for b in BUDGETS:
        n = hit[:b].sum()
        vals += [n / len(gold), float(n == len(gold))]
    idcg = sum(1 / np.log2(j + 2) for j in range(min(10, len(gold))))
    vals.append(float((hit[:10] / np.log2(np.arange(len(hit[:10])) + 2)).sum()) / idcg)
    return np.array(vals)


def expected_metrics(scores, gold):
    """Metrics of one ranking, in expectation over random tie breaking."""
    s = np.round(np.asarray(scores, dtype=np.float64), DEC)
    gs = s[np.asarray(gold)]
    greater = (s[None, :] > gs[:, None]).sum(1)
    equal = (s[None, :] == gs[:, None]).sum(1)
    low = int(np.argmin(gs))
    ng, ne, tied = int(greater[low]), int(equal[low]), int((gs == gs[low]).sum())
    vals = []
    for b in BUDGETS:
        recall = np.clip((b - greater) / equal, 0, 1).mean()
        take = min(ne, max(0, b - ng))
        allhit = float(np.prod([(take - j) / (ne - j) for j in range(tied)])) if take >= tied else 0.0
        vals += [float(recall), allhit]
    dcg = sum(sum(1 / np.log2(j + 2) for j in range(int(g), min(10, int(g + e)))) / e
              for g, e in zip(greater, equal))
    idcg = sum(1 / np.log2(j + 2) for j in range(min(10, len(gold))))
    vals.append(float(dcg / idcg))
    return np.array(vals)


def rank_groups(scores, top=10):
    """Tie groups of the top ``top`` items, best first."""
    s = np.round(np.asarray(scores, dtype=np.float64), DEC)
    if len(s) <= top:
        keep = np.arange(len(s))
    else:
        head = np.argpartition(-s, top - 1)[:top]
        keep = np.flatnonzero(s >= s[head].min())
    order = keep[np.argsort(-s[keep], kind="stable")]
    cuts = np.flatnonzero(s[order][1:] != s[order][:-1]) + 1
    groups = []
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(order)]):
        if a >= top:
            break
        groups.append(order[a:b])
    return groups


def merge_rankings(ranks, budget=10):
    """Fill a shared budget by alternating between the per-entity rankings (no duplicates)."""
    pointers, result, seen = [0] * len(ranks), [], set()
    while len(result) < budget:
        advanced = False
        for j, rank in enumerate(ranks):
            while pointers[j] < len(rank) and int(rank[pointers[j]]) in seen:
                pointers[j] += 1
            if pointers[j] < len(rank):
                doc = int(rank[pointers[j]])
                pointers[j] += 1
                result.append(doc)
                seen.add(doc)
                advanced = True
                if len(result) == budget:
                    break
        if not advanced:
            break
    return result


def balanced_metrics(head_scores, gold, query_id, repeats=32):
    """Per-entity rankings merged round-robin; ties averaged over ``repeats`` draws."""
    if len(head_scores) == 1:
        return expected_metrics(head_scores[0], gold)
    groups = [rank_groups(s) for s in head_scores]
    tied = any(len(g) > 1 for gg in groups for g in gg)
    seed = int.from_bytes(hashlib.sha256(query_id.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(repeats if tied else 1):
        ranks = [np.concatenate([rng.permutation(g) if len(g) > 1 else g for g in gg])[:10]
                 for gg in groups]
        vals.append(ranked_metrics(merge_rankings(ranks), gold))
    return np.mean(vals, 0)


def inclusion(scores, gold, k):
    s = np.round(np.asarray(scores, dtype=np.float64), DEC)
    g = s[gold]
    return float(np.clip((k - (s > g).sum()) / (s == g).sum(), 0, 1))


def entity_balanced(scores, gold):
    """Entity-conditioned protocol: each entity ranks its own candidate cards; the budget is
    split evenly across entities; independent uniform tie breaking."""
    n, out = len(gold), []
    for b in BUDGETS:
        alloc = [b // n + int(j < b % n) for j in range(n)]
        probs = [inclusion(scores[j], gold[j], alloc[j]) for j in range(n)]
        out += [float(np.mean(probs)), float(np.prod(probs))]
    dcg = 0.0
    for j in range(n):
        s = np.round(np.asarray(scores[j], dtype=np.float64), DEC)
        above, tied = int((s > s[gold[j]]).sum()), int((s == s[gold[j]]).sum())
        for rank in range(above, above + tied):
            if rank * n + j < 10:
                dcg += 1 / tied / np.log2(rank * n + j + 2)
    out.append(dcg / sum(1 / np.log2(j + 2) for j in range(n)))
    return np.array(out)


def summarize(values, records, bootstrap=1000, seed=SEED_FILM, names=NAMES):
    """Mean and cluster-bootstrap 95% CI per layout (clusters: entity / entity pair)."""
    values, result = np.asarray(values), {}
    for layout in LAYOUTS:
        ix = [i for i, r in enumerate(records) if r["layout"] == layout]
        if not ix:
            continue
        bins = {}
        for i in ix:
            bins.setdefault(records[i]["cluster"], []).append(values[i])
        cm = np.array([np.mean(v, 0) for _, v in sorted(bins.items())])
        lo = hi = None
        if bootstrap:
            rng = np.random.default_rng(seed)
            boots = cm[rng.integers(0, len(cm), (bootstrap, len(cm)))].mean(1)
            lo, hi = np.quantile(boots, [.025, .975], axis=0)
        mean = values[ix].mean(0)
        result[layout] = dict(n=len(ix), clusters=len(cm), metrics={
            k: dict(mean=float(mean[j]), ci95=[float(lo[j]), float(hi[j])] if bootstrap else None)
            for j, k in enumerate(names)})
    return result


def objective(summary):
    """Validation objective: mean of single R@1, adjacent All@2, crossed All@2."""
    return float(np.mean([summary[x]["metrics"]["recall@1" if x == "single" else "all@2"]["mean"]
                          for x in LAYOUTS]))


def headline(summary):
    return [100 * summary[x]["metrics"]["recall@1" if x == "single" else "all@2"]["mean"]
            for x in LAYOUTS]


def paired(a, b, records, column, draws=10000, seed=SEED_STATS):
    """Cluster-paired bootstrap CI and sign-flip p-value of mean(a - b) per layout."""
    diff = np.asarray(a)[:, column] - np.asarray(b)[:, column]
    result = {}
    for layout in LAYOUTS:
        bins = {}
        for i, r in enumerate(records):
            if r["layout"] == layout:
                bins.setdefault(r["cluster"], []).append(diff[i])
        if not bins:
            continue
        cm = np.array([np.mean(v) for v in bins.values()])
        rng = np.random.default_rng(seed)
        boots = cm[rng.integers(0, len(cm), (draws, len(cm)))].mean(1)
        null = (cm * rng.choice([-1, 1], (draws, len(cm)))).mean(1)
        p = (1 + np.count_nonzero(np.abs(null) >= abs(cm.mean()) - 1e-12)) / (draws + 1)
        result[layout] = dict(delta=float(cm.mean()), ci95=np.quantile(boots, [.025, .975]).tolist(),
                              p_two_sided=float(p), clusters=len(cm))
    return result


def holm(pvalues):
    order, adjusted, running = np.argsort(pvalues), np.empty(len(pvalues)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted.tolist()


def bootstrap_delta(left, right, seed, draws=10000):
    """Per-question i.i.d. paired bootstrap of mean(left - right) (natural RAG)."""
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for st in range(0, draws, 250):
        n = min(250, draws - st)
        means[st:st + n] = delta[rng.integers(0, len(delta), size=(n, len(delta)))].mean(1)
    return {"delta": float(delta.mean()), "ci95": np.quantile(means, [.025, .975]).tolist()}
