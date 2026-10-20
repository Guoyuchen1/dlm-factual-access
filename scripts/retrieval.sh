#!/usr/bin/env bash
# Evidence retrieval from per-entity access states (paper §4, App. F). Run from the repository root.
# DIFFRETRIEVER: clone of https://github.com/ielab/diffretriever at commit 1689527a (baselines only).
set -euo pipefail
POPQA=${POPQA:-data/popqa_questions.csv}
HOTPOT=${HOTPOT:-data/hotpot_validation.parquet}; WIKI2=${WIKI2:-data/2wikimultihopqa/dev.json}
DIFFRETRIEVER=${DIFFRETRIEVER:-}
D=data/retrieval; E=runs/retrieval; R=results/retrieval

# ── Table 5: five-domain PopQA card benchmark, global and entity-conditioned protocols ──
python -m retrieval.data domains --popqa $POPQA --out $D/domains
for M in dream llada qwen; do
  python -m retrieval.encode --data $D/domains --model $M --out $E/domains
  [ -n "$DIFFRETRIEVER" ] && python -m retrieval.baselines --diffretriever $DIFFRETRIEVER \
      --data $D/domains --model $M --out $E/domains
  python -m retrieval.evaluate native --data $D/domains --enc $E/domains --model $M --out $R/domains
  [ -n "$DIFFRETRIEVER" ] && python -m retrieval.evaluate official --data $D/domains --enc $E/domains \
      --model $M --out $R/domains
done
python -m retrieval.evaluate bm25 --data $D/domains --out $R/domains
python -m retrieval.evaluate table --out $R/domains
for M in dream llada qwen bm25; do        # ms/query, batch size 1
  python -m retrieval.timing --data $D/domains --enc $E/domains --results $R/domains --model $M
done

# ── App. F.2: natural comparison-question RAG (HotpotQA, 2WikiMultiHopQA) ──
python -m retrieval.data natural --hotpot $HOTPOT --wiki2 $WIKI2 --out $D/natural
python -m retrieval.encode --data $D/natural --model dream --layers -1 0 27 28 --out $E/natural
python -m retrieval.encode --data $D/natural --model qwen  --layers -1 0 27 28 --out $E/natural
python -m retrieval.encode --data $D/natural --model llada --layers -1 0 31 32 --out $E/natural
if [ -n "$DIFFRETRIEVER" ]; then
  for M in dream llada qwen; do
    python -m retrieval.baselines --diffretriever $DIFFRETRIEVER --data $D/natural --model $M --out $E/natural
  done
fi
python -m retrieval.rag retrieve --data $D/natural --enc $E/natural --out $R/natural
python -m retrieval.rag generate --data $D/natural --out $R/natural
python -m retrieval.rag report   --out $R/natural

# ── App. F.3: causal role of layer-0 relation messages (Dream-7B-Instruct, film-only benchmark) ──
python -m retrieval.data film --popqa $POPQA --out $D/film
python -m retrieval.causal run      --data $D/film --out $R/causal
python -m retrieval.causal evaluate --data $D/film --out $R/causal
