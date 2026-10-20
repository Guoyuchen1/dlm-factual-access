# Data

Place the following files here (the scripts' default paths are shown).

| File | Used by | Source |
|---|---|---|
| `counterfact.json` | mechanism, CounterFact editing, sequential editing | ROME release: <https://rome.baulab.info/data/dsets/counterfact.json> |
| `BAKE_qa.json` | BAKE editing, trigger analysis | BAKE benchmark (Ma et al., 2023), QA-style split with `reverse_qa` / `reverse_judge` probes |
| `QAEdit_augmented.jsonl` | QAEdit editing | QAEdit (Yang et al., 2025) records, each augmented with a declarative `statement` and a `reverse_question` |
| `popqa_questions.csv` | retrieval benchmarks (Table 5, App. F.3) | KEEN release of PopQA: `hf_hub_download("dhgottesman/keen_estimating_knowledge_in_llms", "popqa_questions.csv", repo_type="dataset")` |
| `hotpot_validation.parquet` | natural RAG (App. F.2) | HotpotQA, distractor setting, validation split (Hugging Face parquet export) |
| `2wikimultihopqa/dev.json` | natural RAG (App. F.2) | 2WikiMultiHopQA official release: <https://github.com/Alab-NII/2wikimultihop> |

Derived benchmarks are written to `data/retrieval/` by `python -m retrieval.data`.

Record formats expected by the loaders (`util/data.py`):

* **CounterFact / BAKE**: `requested_rewrite.{prompt, subject, target_new.str, target_true.str}`,
  `paraphrase_prompts`, `neighborhood_prompts`; BAKE additionally `reverse_qa.{prompt, target_new.str, target_true.str}`
  and `reverse_judge.prompt`.
* **QAEdit (JSONL)**: `prompt`, `target`, `subject`, `rephrase`, `locality[{loc, loc_ans}]`, `statement`,
  `reverse_question`, `_index`.
