#!/usr/bin/env bash
# Clean-build runs for RQ1 (false alarms) and calibration.
#   run_clean.sh mlx|llamacpp|mlxcpu <shard> <nshards>
# Writes JSONL to $OUT (default ~/idea4101-work/results/clean). Models:
#   MLX:   $WORK/models/mlx/<name>-q8|q4         (mlx_lm convert, group size 64)
#   GGUF:  $WORK/models/gguf/<name>-Q8_0|Q4_K_M  (convert_hf_to_gguf.py f16 + llama-quantize)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK=${WORK:-$HOME/idea4101-work}; PY=$WORK/venv/bin/python
OUT=${OUT:-$WORK/results/clean}; P=$HERE/../data/prompts.jsonl
HF=$HOME/.cache/huggingface/hub
tokdir() { ls -d $HF/models--$1/snapshots/* | head -1; }
# target | draft (or -) | HF tokenizer repo dir
CONFIGS="SmolLM2-360M-Instruct|SmolLM2-135M-Instruct|HuggingFaceTB--SmolLM2-360M-Instruct
Qwen2.5-0.5B-Instruct|-|Qwen--Qwen2.5-0.5B-Instruct
Qwen2.5-1.5B-Instruct|Qwen2.5-0.5B-Instruct|Qwen--Qwen2.5-1.5B-Instruct"
# Core subset (fixed by position, not by outcome): in each 30-prompt category block, the
# first 5 calibration prompts (j = 0..4) and the first 10 evaluation prompts (j = 10..19).
CORE=$($PY -c "print(','.join(str(i) for i in range(240) if i % 30 < 5 or 10 <= i % 30 < 20))")
mode=$1
# ONLY="name1 name2" restricts the target models (to resume after a partial run)
ONLY=${ONLY:-}
want() { [ -z "$ONLY" ] || [[ " $ONLY " == *" $1 "* ]]; }
case $mode in
mlx)
  echo "$CONFIGS" | while IFS='|' read m d t; do want $m || continue; for q in q8 q4; do
    dr=(); [ "$d" != - ] && dr=(--draft $WORK/models/mlx/$d-$q)
    $PY -W ignore $HERE/run_mlx.py --model $WORK/models/mlx/$m-$q ${dr[@]+"${dr[@]}"} --prompts $P \
      --relations src,rep,batch,prefix,chunk,spec,cont --pids $CORE --out $OUT/mlx_${m}_$q.jsonl --tag "mlx/$m/$q"
  done; done ;;
mlxcpu)
  shard=$2; n=$3
  pids=$($PY -c "c=[int(x) for x in '$CORE'.split(',')]; print(','.join(str(i) for k,i in enumerate(c) if k % $n == $shard))")
  for m in SmolLM2-360M-Instruct Qwen2.5-0.5B-Instruct; do want $m || continue; for q in q8 q4; do
    MR_DEVICE=cpu $PY -W ignore $HERE/run_mlx.py --model $WORK/models/mlx/$m-$q --prompts $P \
      --relations src --pids $pids --out $OUT/mlxcpu_${m}_${q}_s$shard.jsonl --tag "mlx/$m/$q/cpu"
  done; done ;;
llamacpp)
  echo "$CONFIGS" | while IFS='|' read m d t; do want $m || continue; for q in Q8_0 Q4_K_M; do
    dr=(); [ "$d" != - ] && dr=(--draft $WORK/models/gguf/$d-$q.gguf)
    $PY -W ignore $HERE/run_llamacpp.py --gguf $WORK/models/gguf/$m-$q.gguf ${dr[@]+"${dr[@]}"} \
      --hf-tokenizer $(tokdir $t) --prompts $P \
      --relations src,rep,batch,prefix,chunk,spec,cont,backend --pids $CORE --out $OUT/llamacpp_${m}_$q.jsonl \
      --log $WORK/logs/llamacpp_${m}_$q.log --tag "llamacpp/$m/$q"
  done; done ;;
esac
echo "DONE $mode ${2:-}"
