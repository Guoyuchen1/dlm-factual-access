#!/usr/bin/env bash
# Knowledge editing (paper §3, App. D). Run from the repository root after scripts/covariance.sh.
# Every case is edited from the original weights, evaluated and restored; NW workers share NGPU GPUs.
set -euo pipefail
NW=${NW:-8}; NGPU=${NGPU:-4}
CF=${CF:-data/counterfact.json}; BAKE=${BAKE:-data/BAKE_qa.json}; QA=${QA:-data/QAEdit_augmented.jsonl}
OUT=${OUT:-results/editing}; COV="--cov_dir covariance_cache"

run() {   # run <output.json> <editing.run arguments...>
  local out=$1; shift
  for w in $(seq 0 $((NW - 1))); do
    CUDA_VISIBLE_DEVICES=$((w % NGPU)) python -m editing.run "$@" --out "$out" \
        --n_workers $NW --worker_id $w --device cuda:0 &
    sleep 3
  done
  wait
  python -m util.results "${out%.json}_w*of${NW}.json" --out "$out"
}

for M in llada dream; do
  FT_LAYER=$([ $M = llada ] && echo 22 || echo 19)

  # ── Table 2: CounterFact (forward edits; MEMIT over layers 5-7; first 3,000 cases) ──
  CFA="--benchmark counterfact --data $CF --model $M --n_samples 3000 --direction fwd --subject_token first"
  run $OUT/cf_${M}_single_view.json $CFA $COV
  run $OUT/cf_${M}_multi_view.json  $CFA $COV --relation_views --rel_scope fwd
  run $OUT/cf_${M}_ft.json          $CFA --method ft --layers $FT_LAYER

  # ── Table 3: BAKE (reverse QA / judgement probes) ──
  BK="--benchmark bake --data $BAKE --model $M"
  run $OUT/bake_${M}_no_edit.json        $BK --method none
  run $OUT/bake_${M}_single_forward.json $BK $COV --direction fwd --subject_token first --rqa_masks single
  run $OUT/bake_${M}_single_binary.json  $BK $COV --direction both --subject_token first
  run $OUT/bake_${M}_multi_binary.json   $BK $COV --direction both --relation_views
  run $OUT/bake_${M}_ft.json             $BK --method ft --layers $FT_LAYER

  # ── Table 4: QAEdit (declarative statement edit, free decoding; generations are saved) ──
  QE="--benchmark qaedit --data $QA --model $M --direction fwd"
  run $OUT/qa_${M}_single_view.json $QE $COV --subject_token first
  run $OUT/qa_${M}_multi_view.json  $QE $COV --relation_views
  run $OUT/qa_${M}_ft.json          --benchmark qaedit --data $QA --model $M --method ft --layers 22 --direction both
done

# ── App. D.7: + decoding-state views of Park & Jo (appended [MASK] views, partial reveal, KL) ──
run $OUT/qa_llada_multi_view_partial_reveal.json --benchmark qaedit --data $QA --model llada \
    --direction fwd $COV --relation_views --append_views 4 --partial_reveal --kl_factor 0.0625

# ── App. D.3: write position (BAKE, LLaDA) ──
for P in first mean last; do
  run $OUT/bake_llada_multi_binary_$P.json --benchmark bake --data $BAKE --model llada $COV \
      --direction both --relation_views --subject_token $P
done

# ── App. D.4: matched view budget (14 views: 8 templates + 6 relation-masked views) ──
run $OUT/bake_llada_multi_binary_matched.json --benchmark bake --data $BAKE --model llada $COV \
    --direction both --relation_views --templates reduced8
run $OUT/cf_llada_multi_view_matched.json --benchmark counterfact --data $CF --model llada --n_samples 3000 \
    $COV --direction fwd --subject_token first --relation_views --rel_scope fwd --templates reduced8

# ── App. D.4: KL regularisation, whitening statistics, context templates (CounterFact) ──
CFL="--benchmark counterfact --data $CF --direction fwd --subject_token first"
for M in llada dream; do
  run $OUT/cf_${M}_multi_view_kl.json $CFL --model $M --n_samples 3000 $COV --relation_views --rel_scope fwd \
      --kl_factor 0.0625
done
run $OUT/cf_llada_multi_view_no_whitening.json    $CFL --model llada --n_samples 1000 --relation_views --rel_scope fwd
run $OUT/cf_llada_multi_view_clean_whitening.json $CFL --model llada --n_samples 1000 --relation_views --rel_scope fwd \
    --cov_dir covariance_clean
for M in llada dream; do
  for T in none prefix full; do
    run $OUT/cf_${M}_templates_$T.json $CFL --model $M --n_samples 500 $COV --templates $T
  done
done

# ── App. D.5 / Fig. 11: sequential ROME edits (layer 7), Single- vs Multi-Binary ──
python -m editing.sequential --data $CF --model llada --layer 7 --checkpoints 1 10 25 50 100 \
    --cov_dir covariance_cache --out_dir $OUT/sequential

# ── §3.2.4 / Fig. 4: trigger strength of M1 / M2 / M3 on 1,000 BAKE edits (ROME, layer 7) ──
python -m editing.trigger --data $BAKE --model llada --layer 7 --cases 0-999 \
    --cov_dir covariance_cache --out_dir $OUT/trigger
