#!/usr/bin/env bash
# Key second moments for whitened edits (paper App. C.1), estimated once per model and layer.
# TEXT: JSONL ({"text": ...}) or plain-text Wikipedia dump; leave empty to stream WikiText-103.
set -euo pipefail
TEXT=${TEXT:-}
for MODEL in llada dream; do
  # masked-input statistics (main setting): MEMIT layers 5-7 (layer 7 also serves ROME / trigger analysis)
  python -m util.covariance --model $MODEL --layers 5 6 7 --text_path "$TEXT" --out_dir covariance_cache
done
# clean-text statistics for the whitening ablation (App. D.4, Table 14)
python -m util.covariance --model llada --layers 5 6 7 --text_path "$TEXT" --clean --out_dir covariance_clean
