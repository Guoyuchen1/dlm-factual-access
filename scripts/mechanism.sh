#!/usr/bin/env bash
# Mechanism analyses (paper §2, App. B). One GPU each; run from the repository root.
set -euo pipefail
CF=${CF:-data/counterfact.json}
OUT=${OUT:-results/mechanism}

# Fig. 2   sliding-window tracing (w=10, window [c-5, c+5]) by token role, LLaDA
python -m mechanism.run window     --model llada --data $CF --n_facts 1000 --out_dir $OUT/llada

# Fig. 3   single-layer restoration at the subject (attention vs MLP inside the two peaks)
python -m mechanism.run layerwise  --model llada --data $CF --n_facts 3000 --out_dir $OUT/llada

# Fig. 5   early-block decomposition (L0 attention, MLPs 1-8, their combination)
python -m mechanism.run decompose  --model llada --data $CF --n_facts 1000 --out_dir $OUT/llada

# Table 1  layer-0 attention surgery on the subject rows (first 80 facts that pass the filters)
python -m mechanism.run surgery    --model llada --data $CF --n_facts 500 --max_facts 80 --out_dir $OUT/llada

# App. B.1 selective peak restoration x channel     App. B.2 restore one peak, block the other
python -m mechanism.run peaks      --model llada --data $CF --n_facts 3000 --out_dir $OUT/llada
python -m mechanism.run cross_peak --model llada --data $CF --n_facts 3000 --out_dir $OUT/llada

# App. B.3 restoration at the [MASK] readout position (compare with Fig. 3)
python -m mechanism.run layerwise  --model llada --data $CF --n_facts 1000 --restore mask --out_dir $OUT/llada

# App. B.4 Dream-7B 1-D trace at role positions (block w=1, attention/MLP w=10)
python -m mechanism.run role_trace --model dream --data $CF --n_facts 2000 --max_pass 500 \
    --min_clean 0.1 --min_effect 0.02 --clip 0 1.5 --out_dir $OUT/dream

# App. B.5 LLaDA trace with the subject masked and the object visible
python -m mechanism.run role_trace --model llada --side subject --data $CF --n_facts 200 \
    --min_clean 0.05 --min_effect 0.01 --out_dir $OUT/llada
