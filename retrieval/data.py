"""Retrieval benchmarks (paper §4.1, App. F).

    domains  five-domain PopQA card benchmark (Table 5): 5,528 cards, 3,600 val / 10,800 test queries
    film     earlier film-only version (App. F.3):        3,745 cards, 5,196 test queries
    natural  HotpotQA / 2WikiMultiHopQA comparison questions (App. F.2)

Every query record carries the character spans of its entities (``targets``), the
gold card ids and a bootstrap ``cluster``. Splits and orderings are deterministic.

    python -m retrieval.data domains --popqa data/popqa_questions.csv --out data/retrieval/domains
    python -m retrieval.data film    --popqa data/popqa_questions.csv --out data/retrieval/film
    python -m retrieval.data natural --hotpot data/hotpot_validation.parquet \
        --wiki2 data/2wiki/dev.json --out data/retrieval/natural

``popqa_questions.csv`` comes from the KEEN release:
    hf_hub_download("dhgottesman/keen_estimating_knowledge_in_llms",
                    "popqa_questions.csv", repo_type="dataset")
"""

import argparse
import hashlib
import itertools
import json
import random
import re
from collections import Counter
from itertools import combinations

from retrieval.common import SEED_DOMAINS, SEED_FILM, writej, writel

DOMAINS = {
    "film_production": ["director", "composer", "screenwriter", "producer"],
    "person_attributes": ["occupation", "country of citizenship", "place of birth",
                          "languages spoken, written or signed"],
    "sports_people": ["sport", "member of sports team", "position played on team / speciality",
                      "country of citizenship"],
    "family_relations": ["father", "mother", "spouse", "sibling"],
    "written_works": ["author", "genre", "publisher", "language of work or name"],
}
LABELS = {r: r for rs in DOMAINS.values() for r in rs}
LABELS.update({"languages spoken, written or signed": "spoken or written language",
               "member of sports team": "sports team",
               "position played on team / speciality": "playing position",
               "language of work or name": "language of the work"})
ASSIGNMENT_ORDER = ["sports_people", "family_relations", "written_works", "film_production",
                    "person_attributes"]
FILM = DOMAINS["film_production"]
VERBS = {"director": ("directed", "direction", "directing"),
         "composer": ("composed the music for", "musical score", "composing the score for"),
         "screenwriter": ("wrote the screenplay for", "screenplay", "writing the screenplay for"),
         "producer": ("produced", "production", "producing")}


def render(template, subjects):
    """Fill @S0@/@S1@ and record entity character spans by construction."""
    out, spans, cursor = "", {}, 0
    for m in re.finditer(r"@S(\d+)@", template):
        out += template[cursor:m.start()]
        i, a = int(m.group(1)), len(out)
        out += subjects[i]
        spans.setdefault(i, [a, len(out)])
        cursor = m.end()
    return out + template[cursor:], spans


def span(text, phrase, start=0):
    a = text.index(phrase, start)
    return [a, a + len(phrase)]


def dual_clauses(text, sp, layout):
    if layout == "adjacent":
        cut = text.index('; for "', sp[1][0] - 8)
        return [[0, cut], [cut + 2, len(text) - 3]]
    cut = text.index(" and the ", sp[1][1])
    return [[text.index("identify the ", sp[1][1]), cut], [cut + 5, len(text) - 3]]


def dual_template(labels, layout):
    if layout == "adjacent":
        return f'Q: For "@S0@", identify the {labels[0]}; for "@S1@", identify the {labels[1]}.\nA:'
    return (f'Q: For "@S0@" and "@S1@", identify the {labels[0]} for the former and the '
            f'{labels[1]} for the latter.\nA:')


def entity_names(frame):
    """Most frequent surface name per subject URI (ties broken lexically)."""
    names = {}
    for uri, g in frame.groupby("s_uri", sort=True):
        c = Counter(str(x) for x in g.subj.dropna())
        names[uri] = sorted(c, key=lambda x: (-c[x], x))[0] if c else ""
    return names


def facts_for(g, relations):
    out = []
    for r in relations:
        rows = g[g.prop == r]
        objects = sorted({str(x).strip() for x in rows.obj.dropna() if str(x).strip()})
        oids = sorted({str(x).strip() for x in rows.o_uri.dropna() if str(x).strip()})
        if objects and oids:
            out.append(dict(relation=r, objects=objects, object_ids=oids,
                            source_row_ids=[int(i) for i in rows.index]))
    return out


def card_text(subject, label, objects):
    return f'For "{subject}", the {label} is ' + " / ".join(objects) + "."


def write(out, entities, cards, records, meta):
    for name, rows in [("entities.jsonl", entities), ("cards.jsonl", cards),
                       ("inputs.jsonl", records)]:
        writel(f"{out}/{name}", rows)
    meta.update(n_entities=len(entities), n_cards=len(cards),
                inputs=dict(Counter(f"{r['kind']}.{r['split']}" for r in records)))
    writej(f"{out}/manifest.json", meta)
    print(json.dumps(meta, indent=1))


# ── five-domain benchmark (Table 5) ────────────────────────────────────────

def build_domains(popqa, out, n_val=20, n_test=60, seed=SEED_DOMAINS):
    import pandas as pd
    frame = pd.read_csv(popqa, index_col=0)
    grouped = {u: g for u, g in frame.groupby("s_uri", sort=True)}
    names = entity_names(frame)
    counts = Counter(x.casefold() for x in names.values() if x)
    valid = {u for u, s in names.items()
             if s.strip() and len(s) <= 160 and "\n" not in s and counts[s.casefold()] == 1}
    eligible = {d: {u for u, g in grouped.items() if set(rs) <= set(g.prop) and u in valid}
                for d, rs in DOMAINS.items()}
    used, assigned = set(), {}
    for d in ASSIGNMENT_ORDER:                    # disjoint entity sets across domains
        assigned[d] = eligible[d] - used
        used |= assigned[d]

    entities = []
    for d in DOMAINS:
        ids = sorted(assigned[d], key=lambda u: hashlib.sha256(f"{seed}:{d}:{u}".encode()).digest())
        for i, uri in enumerate(ids):
            split = "val" if i < n_val else "test" if i < n_val + n_test else "development"
            entities.append(dict(entity_id=uri.rsplit("/", 1)[-1], s_uri=uri, subject=names[uri],
                                 domain=d, split=split, facts=facts_for(grouped[uri], DOMAINS[d])))

    def target(text, subj, rel, ss, clause):
        return dict(subject=subj, relation=rel, relation_label=LABELS[rel], subject_span=ss,
                    relation_span=span(text, LABELS[rel], clause[0]), clause_span=clause)

    cards, records = [], []
    for e in entities:
        for f in e["facts"]:
            text = card_text(e["subject"], LABELS[f["relation"]], f["objects"])
            cid = f'{e["entity_id"]}:{f["relation"]}'
            cards.append(dict(card_id=cid, entity_id=e["entity_id"], subject=e["subject"],
                              domain=e["domain"], split=e["split"], text=text, **f))
            records.append(dict(input_id="bank:" + cid, kind="bank", split=e["split"],
                                layout="evidence", domain=e["domain"], text=text,
                                targets=[target(text, e["subject"], f["relation"],
                                                span(text, e["subject"]), [0, len(text)])],
                                gold=[cid], cluster=e["entity_id"]))
    single = {"val": ['Q: Provide the {} associated with "@S0@".\nA:',
                      'Q: For "@S0@", retrieve its {}.\nA:',
                      'Q: Which fact states the {} for "@S0@"?\nA:'],
              "test": ['Q: Identify the {} associated with "@S0@".\nA:',
                       'Q: Regarding "@S0@", give its {}.\nA:',
                       'Q: What value is recorded as the {} of "@S0@"?\nA:']}
    for e in entities:
        if e["split"] not in ("val", "test"):
            continue
        for r in DOMAINS[e["domain"]]:
            for v in range(3):
                text, sp = render(single[e["split"]][v].replace("{}", LABELS[r]), [e["subject"]])
                records.append(dict(input_id=f'single:{e["entity_id"]}:{r}:{v}', kind="single",
                                    split=e["split"], layout="single", domain=e["domain"],
                                    variant=v, text=text,
                                    targets=[target(text, e["subject"], r, sp[0], [0, len(text)])],
                                    gold=[f'{e["entity_id"]}:{r}'], cluster=e["entity_id"]))
    for split in ("val", "test"):
        for d, rels in DOMAINS.items():
            group = sorted([e for e in entities if e["split"] == split and e["domain"] == d],
                           key=lambda e: e["entity_id"])
            random.Random(f"{seed}:{split}:{d}").shuffle(group)
            for p in range(0, len(group), 2):
                pair = group[p:p + 2]
                pair_id = ":".join(sorted(e["entity_id"] for e in pair))
                for order in (0, 1):
                    ab = pair if order == 0 else pair[::-1]
                    subjects = [e["subject"] for e in ab]
                    for ra, rb in combinations(rels, 2):
                        for swap in (0, 1):
                            rs = [ra, rb] if swap == 0 else [rb, ra]
                            for layout in ("adjacent", "crossed"):
                                text, sp = render(dual_template([LABELS[r] for r in rs], layout),
                                                  subjects)
                                cl = dual_clauses(text, sp, layout)
                                records.append(dict(
                                    input_id=f"dual:{d}:{pair_id}:{order}:{ra}:{rb}:{swap}:{layout}",
                                    kind="dual", split=split, layout=layout, domain=d, text=text,
                                    targets=[target(text, s, r, sp[j], cl[j])
                                             for j, (s, r) in enumerate(zip(subjects, rs))],
                                    gold=[f'{e["entity_id"]}:{r}' for e, r in zip(ab, rs)],
                                    cluster=f"{d}:{pair_id}", order=order, swap=swap,
                                    counterfactual_group=f"{d}:{pair_id}:{order}:{ra}:{rb}:{layout}"))
    random.Random(seed).shuffle(cards)            # label-independent bank order
    bank = {r["gold"][0]: r for r in records if r["kind"] == "bank"}
    records = [bank[c["card_id"]] for c in cards] + [r for r in records if r["kind"] != "bank"]
    write(out, entities, cards, records, dict(benchmark="domains", seed=seed, domains=DOMAINS))


# ── film-only benchmark (App. F.3) ─────────────────────────────────────────

def film_pilot_split(frame, n=500, seed=SEED_FILM):
    """URIs of the 500-entity pilot and of its validation part (60/20/20 split)."""
    x = frame[frame.prop.isin(FILM)]
    cands = []
    for uri, g in x.groupby("s_uri", sort=True):
        if set(g.prop) != set(FILM):
            continue
        c = Counter(str(s) for s in g.subj.dropna())
        if not c:
            continue
        subj = sorted(c, key=lambda s: (-c[s], s))[0]
        if not subj.strip() or len(subj) > 160 or "\n" in subj or len(facts_for(g, FILM)) < 4:
            continue
        cands.append((uri, subj))
    counts = Counter(s.casefold() for _, s in cands)
    unique = [u for u, s in cands if counts[s.casefold()] == 1]
    random.Random(seed).shuffle(unique)
    chosen = unique[:n]
    return set(chosen), set(chosen[n * 6 // 10:n * 8 // 10])


def build_film(popqa, out, seed=SEED_FILM):
    import pandas as pd
    frame = pd.read_csv(popqa, index_col=0)
    pilot, pilot_val = film_pilot_split(frame)
    entities = []
    for uri, g in frame[frame.prop.isin(FILM)].groupby("s_uri", sort=True):
        c = Counter(str(x) for x in g.subj.dropna())
        if not c:
            continue
        subj = sorted(c, key=lambda x: (-c[x], x))[0]
        facts = facts_for(g, FILM)
        if subj.strip() and len(subj) <= 160 and "\n" not in subj and facts:
            entities.append(dict(s_uri=uri, subject=subj, facts=facts))
    counts = Counter(e["subject"].casefold() for e in entities)
    entities = [e for e in entities if counts[e["subject"].casefold()] == 1]
    for e in entities:
        full = len(e["facts"]) == 4
        e["split"] = (("val" if e["s_uri"] in pilot_val else "development") if full and e["s_uri"] in pilot
                      else "test" if full else "distractor")
        e["entity_id"] = e["s_uri"].rsplit("/", 1)[-1]
    rng = random.Random(seed)
    rng.shuffle(entities)

    def target(text, subj, rel, ss, clause):
        c = text[clause[0]:clause[1]]
        word = rel if rel in c else next(w for w in sorted(VERBS[rel], key=len, reverse=True) if w in c)
        return dict(subject=subj, relation=rel, relation_label=rel, subject_span=ss,
                    relation_span=span(text, word, clause[0]), clause_span=clause)

    single = {"val": ['Which person {v} "@S0@"?', 'Regarding "@S0@", who is its {r}?',
                      'Give the name of whoever handled the {n} of "@S0@".'],
              "test": ['Can you name who {v} "@S0@"?', '"@S0@": who was the {r}?',
                       'Who was responsible for {g} "@S0@"?']}
    cards, records = [], []
    for e in entities:
        for f in e["facts"]:
            text = card_text(e["subject"], f["relation"], f["objects"])
            cid = f'{e["entity_id"]}:{f["relation"]}'
            cards.append(dict(card_id=cid, entity_id=e["entity_id"], subject=e["subject"],
                              split=e["split"], text=text, **f))
            records.append(dict(input_id="bank:" + cid, kind="bank", split=e["split"],
                                layout="evidence", text=text,
                                targets=[target(text, e["subject"], f["relation"],
                                                span(text, e["subject"]), [0, len(text)])],
                                gold=[cid], cluster=e["entity_id"]))
    for e in entities:
        if e["split"] not in ("val", "test"):
            continue
        for r in FILM:
            v_, n_, g_ = VERBS[r]
            for v in range(3):
                q = "Q: " + single[e["split"]][v].format(v=v_, r=r, n=n_, g=g_) + "\nA:"
                text, sp = render(q, [e["subject"]])
                records.append(dict(input_id=f'single:{e["entity_id"]}:{r}:{v}', kind="single",
                                    split=e["split"], layout="single", variant=v, text=text,
                                    targets=[target(text, e["subject"], r, sp[0], [0, len(text)])],
                                    gold=[f'{e["entity_id"]}:{r}'], cluster=e["entity_id"]))
    for split in ("val", "test"):
        group = [e for e in entities if e["split"] == split]
        for i in range(0, len(group) - 1, 2):
            pair = group[i:i + 2]
            pair_id = ":".join(sorted(e["entity_id"] for e in pair))
            for order in (0, 1):
                ab = pair if order == 0 else pair[::-1]
                subjects = [e["subject"] for e in ab]
                for ra, rb in combinations(FILM, 2):
                    for swap in (0, 1):
                        rs = [ra, rb] if swap == 0 else [rb, ra]
                        for layout in ("adjacent", "crossed"):
                            text, sp = render(dual_template(rs, layout), subjects)
                            cl = dual_clauses(text, sp, layout)
                            records.append(dict(
                                input_id=f"dual:{pair_id}:{order}:{ra}:{rb}:{swap}:{layout}",
                                kind="dual", split=split, layout=layout, text=text,
                                targets=[target(text, s, r, sp[j], cl[j])
                                         for j, (s, r) in enumerate(zip(subjects, rs))],
                                gold=[f'{e["entity_id"]}:{r}' for e, r in zip(ab, rs)],
                                cluster=pair_id, order=order, swap=swap,
                                counterfactual_group=f"{pair_id}:{order}:{ra}:{rb}:{layout}"))
    rng.shuffle(cards)                            # same generator, after the entity shuffle
    bank = {r["gold"][0]: r for r in records if r["kind"] == "bank"}
    records = [bank[c["card_id"]] for c in cards] + [r for r in records if r["kind"] != "bank"]
    write(out, entities, cards, records, dict(benchmark="film", seed=seed, relations=FILM))


# ── natural comparison questions (App. F.2) ────────────────────────────────

def title_mentions(question, titles):
    """Unambiguous, non-overlapping mentions of context titles (or de-parenthesised aliases)."""
    hits = []
    for index, title in enumerate(titles):
        for alias, exact in [(title, 1), (re.sub(r"\s*\([^)]*\)\s*$", "", title), 0)]:
            if len(alias) < 2:
                continue
            pattern = r"(?<!\w)" + re.escape(alias).replace(r"\ ", r"\s+") + r"(?!\w)"
            for m in re.finditer(pattern, question, re.I):
                hits.append((m.start(), m.end(), index, title, alias, exact))
    cands = []
    for _, grp in itertools.groupby(sorted(hits, key=lambda x: (x[0], x[1])), key=lambda x: (x[0], x[1])):
        grp = list(grp)
        best = max(x[5] for x in grp)
        grp = [x for x in grp if x[5] == best]
        if len({x[3] for x in grp}) == 1:
            cands.append(grp[0])
    kept = []
    for h in sorted(cands, key=lambda x: (x[0], -(x[1] - x[0]))):
        if not any(not (h[1] <= o[0] or h[0] >= o[1]) for o in kept):
            kept.append(h)
    return kept


def resolve_gold(context, pairs):
    """Tolerate title-casing drift; require two distinct gold titles with valid sentence ids."""
    titles = {t for t, _ in context}
    folded = {}
    for t in titles:
        folded.setdefault(t.casefold(), []).append(t)
    out = []
    for title, idx in pairs:
        if title in titles:
            actual = title
        else:
            matches = folded.get(str(title).casefold(), [])
            if len(matches) != 1:
                return None
            actual = matches[0]
        sents = next(s for t, s in context if t == actual)
        if not 0 <= idx < len(sents):
            return None
        out.append((actual, idx))
    return out if len({t for t, _ in out}) == 2 else None


def build_natural(hotpot, wiki2, out, n_val=100, seed=SEED_DOMAINS):
    import pandas as pd
    sources = [("hotpotqa", [x for x in pd.read_parquet(hotpot).to_dict("records")
                             if x["type"] == "comparison"]),
               ("2wikimultihopqa", [x for x in json.load(open(wiki2, encoding="utf-8"))
                                    if x["type"] == "comparison"])]
    tgt = lambda s: {"subject_span": s, "relation_span": s, "clause_span": s}
    queries, docs = [], {}
    for dataset, rows in sources:
        eligible = []
        for row in rows:
            if dataset == "hotpotqa":
                context = [(str(t), list(s)) for t, s in zip(row["context"]["title"],
                                                              row["context"]["sentences"])]
                pairs = list(zip(row["supporting_facts"]["title"],
                                 map(int, row["supporting_facts"]["sent_id"])))
                qid = row["id"]
            else:
                context = [(x[0], x[1]) for x in row["context"]]
                pairs = [(x[0], int(x[1])) for x in row["supporting_facts"]]
                qid = row["_id"]
            pairs = resolve_gold(context, pairs)
            mentions = title_mentions(row["question"], [t for t, _ in context]) if pairs else []
            if pairs and len(mentions) == 2:
                eligible.append((qid, row, context, pairs, mentions))
        eligible.sort(key=lambda x: hashlib.sha256(f"{seed}:{dataset}:{x[0]}".encode()).digest())
        for i, (qid, row, context, pairs, mentions) in enumerate(eligible):
            ids, cands = {}, []
            for title, sents in context:
                for si, sent in enumerate(sents):
                    sent = re.sub(r"\s+", " ", str(sent)).strip()
                    if not sent:
                        continue
                    did = dataset + ":d:" + hashlib.sha256((title + "\0" + sent).encode()).hexdigest()[:20]
                    ids[title, si] = did
                    cands.append(did)
                    docs.setdefault(did, {"input_id": "bank:" + did, "doc_id": did, "kind": "bank",
                                          "dataset": dataset, "text": f"{title}: {sent}",
                                          "title": title, "targets": [tgt([0, len(title)])]})
            groups = [[ids[p] for p in pairs if p[0] == t and p in ids]
                      for t in dict.fromkeys(p[0] for p in pairs)]
            mentions.sort(key=lambda x: x[0])
            queries.append({"input_id": f"query:{dataset}:{qid}", "kind": "query", "dataset": dataset,
                            "split": "val" if i < n_val else "test", "text": row["question"],
                            "answer": row["answer"], "targets": [tgt([m[0], m[1]]) for m in mentions],
                            "linked_titles": [m[3] for m in mentions],
                            "candidates": list(dict.fromkeys(cands)),
                            "gold": list(dict.fromkeys(ids[p] for p in pairs if p in ids)),
                            "gold_groups": groups})
    docs = sorted(docs.values(), key=lambda d: d["doc_id"])
    queries.sort(key=lambda q: q["input_id"])
    writel(f"{out}/docs.jsonl", docs)
    writel(f"{out}/queries.jsonl", queries)
    writel(f"{out}/inputs.jsonl", sorted(docs, key=lambda d: d["input_id"]) + queries)
    writej(f"{out}/manifest.json", dict(benchmark="natural", seed=seed, docs=len(docs),
                                        queries=dict(Counter(f"{q['dataset']}.{q['split']}"
                                                             for q in queries))))
    print(f"{len(docs)} docs, {len(queries)} queries -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("benchmark", choices=["domains", "film", "natural"])
    ap.add_argument("--popqa", help="popqa_questions.csv (KEEN release)")
    ap.add_argument("--hotpot", help="HotpotQA distractor validation parquet")
    ap.add_argument("--wiki2", help="2WikiMultiHopQA dev.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.benchmark == "domains":
        build_domains(a.popqa, a.out)
    elif a.benchmark == "film":
        build_film(a.popqa, a.out)
    else:
        build_natural(a.hotpot, a.wiki2, a.out)


if __name__ == "__main__":
    main()
