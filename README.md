# Factual Access States in Diffusion Language Models

Code for *Factual Access States in Diffusion Language Models: From Mechanism to Knowledge Editing and Retrieval*.

In a masked diffusion language model (LLaDA-8B, Dream-7B), layer-0 attention routes the wording of a
relation into the position of whichever entity is visible, and the early MLPs look the fact up on this
fused representation, the **factual access state**. The repository contains the three parts of the paper:

* **`mechanism/`**: mask-native causal tracing and layer-0 attention surgery that locate the state (§2, App. B);
* **`editing/`**: **Multi-View Edit**, which writes one shared value per direction over a family of masked
  views of a single statement, plus the FT+L baseline and all editing analyses (§3, App. C–E);
* **`retrieval/`**: per-entity access states as training-free, relation-specific retrieval vectors (§4, App. F);
* **`util/`**: model loading, data loaders, key covariance estimation and result handling, shared by all parts.

## Layout

```
util/
  models.py       LLaDA / Dream adapter (module handles, mask id, Dream BOS/logit shift)
  tokens.py       span finding and target tokenisation
  data.py         CounterFact / BAKE / QAEdit loaders, sharding
  covariance.py   key second moments under the DLM masking distribution (CLI)
  results.py      result files, summaries, shard merging (CLI)
mechanism/
  tracing.py      clean/corrupted inputs, restore/block patching, indirect effect, role alignment
  surgery.py      layer-0 attention surgery
  plots.py        figures
  run.py          CLI: window | layerwise | decompose | peaks | cross_peak | surgery | role_trace
editing/
  views.py        view family: V_obj, V_ctx (templates), V_rel (relation-masked), V_rev, QAEdit views
  editor.py       shared-value optimisation, key averaging, whitened rank-one ROME/MEMIT update
  ft.py           FT+L baseline (fp32 shadow weights, L-inf constraint, masked-diffusion ELBO)
  evaluate.py     CounterFact / BAKE / QAEdit metrics, diffusion decoding
  run.py          CLI: edit + evaluate on any benchmark / model / method
  sequential.py   stability under sequential editing (App. D.5)
  trigger.py      trigger-strength analysis (§3.2.4)
retrieval/
  data.py         five-domain PopQA benchmark, film-only benchmark, HotpotQA/2Wiki comparison questions
  encode.py       per-entity readouts (clean input / retrieval prompt) at a grid of layers
  metrics.py      budget metrics with exact tie expectations, cluster bootstrap, paired tests
  evaluate.py     validation-locked selection, global and entity-conditioned protocols, BM25
  baselines.py    released DiffRetriever / PromptReps encoders (upstream code)
  rag.py          natural comparison-question RAG with a frozen reader
  causal.py       causal intervention on layer-0 relation messages
  timing.py       batch-one latency
scripts/          one launcher per part, with the configuration of every reported row
```

## Setup

```bash
pip install -r requirements.txt
```

Checkpoints are downloaded from the Hugging Face Hub (`GSAI-ML/LLaDA-8B-Base`, `Dream-org/Dream-v0-Base-7B`
for mechanism and editing; the Instruct variants and `Qwen/Qwen2.5-7B-Instruct` for retrieval). Every
experiment runs on a single 80 GB GPU in bfloat16, except the causal retrieval intervention (float32).
Datasets are listed in [`data/README.md`](data/README.md).

## Usage

```bash
# key covariance for whitened edits (once per model and layer)
python -m util.covariance --model llada --layers 5 6 7 --text_path wiki.jsonl --out_dir covariance_cache

# Multi-View Edit on BAKE (forward + reverse, relation-masked views, MEMIT over layers 5-7)
python -m editing.run --benchmark bake --data data/BAKE_qa.json --model llada \
    --direction both --relation_views --cov_dir covariance_cache --out results/bake_llada.json

# Single-View baseline: drop --relation_views; forward-only: --direction fwd; ROME: --algo rome --layers 7
# FT+L: --method ft --layers 22; unedited model: --method none

# layer-0 attention surgery (Table 1)
python -m mechanism.run surgery --model llada --data data/counterfact.json

# per-entity retrieval on the PopQA card benchmark
python -m retrieval.data domains --popqa data/popqa_questions.csv --out data/retrieval/domains
python -m retrieval.encode --data data/retrieval/domains --model dream --out runs/retrieval/domains
python -m retrieval.evaluate native --data data/retrieval/domains --enc runs/retrieval/domains \
    --model dream --out results/retrieval/domains
```

Multi-GPU runs shard the data with `--n_workers N --worker_id i`; `python -m util.results <shards> --out <file>`
merges the shards and prints the summary.

## Reproducing the paper

| Paper | Command |
|---|---|
| Fig. 2, 3, 5, Table 1, App. B.1–B.5 | `bash scripts/mechanism.sh` |
| key covariance (App. C.1) | `bash scripts/covariance.sh` |
| Tables 2–4, App. D.3–D.7, Fig. 4, Fig. 11 | `bash scripts/editing.sh` |
| Table 5, App. F.2, App. F.3 | `bash scripts/retrieval.sh` |

Each section of the scripts is labelled with the table or figure it produces.

## Implementation notes

* **Coordinates.** All positions are indices into the prompt tokens. Dream keeps Qwen2.5's autoregressive
  head; `util.models.DLM` prepends BOS and shifts the logits back by one, so `logits[:, p]` predicts token
  `p` for both models, and module hooks add `DLM.offset` (1 for Dream).
* **Editing defaults** (`editing/run.py`): Adam, lr 5e-2, 130 steps (120 for QAEdit) with early stop at loss
  0.09, relative weight decay 0.5, clamp 3.0 · ‖z0‖ (4.0 for QAEdit on LLaDA); relation-masked views with
  ρ ∈ {0.4, 0.7}, three draws each; values are fitted at the last edit layer and spread MEMIT-style over the
  edit layers. Whitening uses the masked-input covariance; `--cov_lambda` adds a ridge term (0 by default).
* **QAEdit** answers are generated with LLaDA's low-confidence remasking sampler and saved with the source
  question, the gold answer and exact-match / containment scores, for grading as exact, partial or wrong.
* **Retrieval baselines.** DiffRetriever and PromptReps are run with the released code of
  <https://github.com/ielab/diffretriever> (commit `1689527a`); pass a clone with `--diffretriever`.
* Seeds: relation-mask sampling uses `seed + case_id`; retrieval splits and bootstrap use fixed seeds in
  `retrieval/common.py`.

## Citation

```bibtex
@inproceedings{factual-access-states,
  title  = {Factual Access States in Diffusion Language Models: From Mechanism to Knowledge Editing and Retrieval},
  author = {Anonymous},
  year   = {2027},
  note   = {Under review}
}
```
