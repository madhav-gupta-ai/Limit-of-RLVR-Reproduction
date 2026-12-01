#!/bin/bash
# Samples the chunks listed in a job file (see runs/), one after another, with the authors' eval_math_nodes.sh,
# and moves each finished chunk into samples/. Chunks already in samples/ are skipped, so re-running is always safe.
# Job lines: <model> <benchmark> <seed> <max_tokens> [template (default qwen-boxed)] [n_sampling (default 32)]
# usage: scripts/run_chunks.sh runs/roussette.txt      (after ./setup.sh gpu ...; one GPU, ~55 min per 7B chunk on AIME24)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
JOBS=$(readlink -f "$1")   # absolute: the script cd-s before reading it
mkdir -p $ROOT/logs
cd $ROOT/limit-of-RLVR/math
source $ROOT/env/bin/activate
export HF_HOME=${HF_HOME:-$ROOT/.cache/huggingface} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1   # math_eval.py hardcodes max_model_len=32768; the 4k-context Math-7B models only warn with this (max_tokens 3000 keeps them inside 4096)
while read -u 3 model bench seed maxtok tmpl n; do
  [[ -z $model || $model == \#* ]] && continue
  tmpl=${tmpl:-qwen-boxed}; n=${n:-32}
  run=${model}_${bench}_temp0.6_n${n}_seed${seed}; [ $tmpl != qwen-boxed ] && run=${model}_${bench}_${tmpl}${maxtok}_temp0.6_n${n}_seed${seed}
  dir=examples/math_eval/EVAL/checkpoints/$run
  [ -d $ROOT/samples/$run ] && continue
  rm -rf $dir
  echo "START $run $(date)"
  bash eval_math_nodes.sh --run_name $run --init_model $model --template $tmpl --tp_size 1 --add_step_0 true --temperature 0.6 --top_p 0.95 --max_tokens $maxtok --benchmarks $bench --n_sampling $n --just_wandb false --seed $seed > $ROOT/logs/$run.log 2>&1 < /dev/null
  if [ -f $dir/eval_results/eval_results.csv ]; then
    mkdir -p $ROOT/samples/$run && mv $dir/eval_results $ROOT/samples/$run/ && rm -rf $dir
    echo "DONE  $run $(date)"
  else
    rm -rf $dir   # failed or killed chunk: leave nothing behind so it is retried next time
    echo "FAILED $run, see logs/$run.log"
  fi
done 3< $JOBS
