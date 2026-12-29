#!/usr/bin/env bash
# Mutation analysis (RQ2). Every seeded fault runs on the evaluation pids of the CORE subset
# (80 prompts) with every relation; the margin oracle's epsilon comes from the clean runs'
# calibration pairs of the same configuration (results/clean).
#   run_mutants.sh mlx     14 mutants (mutants/mlx_mutants.py), each a private copy of mlx_lm
#                          put first on PYTHONPATH
#   run_mutants.sh llama   8 mutants (mutants/llamacpp_mutants.py) applied to $WORK/llama.cpp-mut,
#                          llama-server rebuilt incrementally, the file restored with git checkout
# Two configurations per engine: SmolLM2-360M (llama architecture) + 135M draft, and
# Qwen2.5-1.5B (qwen2 architecture) + 0.5B draft. Mutants in the llama model file (M10, M11, L08)
# are not reached by Qwen2.5; they are run anyway and reported as such.
# Resumable: a finished output gets a .ok marker and is skipped on a rerun.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; MUT=$HERE/../mutants
WORK=${WORK:-$HOME/idea4101-work}; PY=$WORK/venv/bin/python
OUT=${OUT:-$WORK/results/mutants}; P=$HERE/../data/prompts.jsonl
HF=$HOME/.cache/huggingface/hub
tokdir() { ls -d $HF/models--$1/snapshots/* | head -1; }
EVAL=$($PY -c "print(','.join(str(i) for i in range(240) if 10 <= i % 30 < 20))")
CONFIGS="SmolLM2-360M-Instruct|SmolLM2-135M-Instruct|HuggingFaceTB--SmolLM2-360M-Instruct
Qwen2.5-1.5B-Instruct|Qwen2.5-0.5B-Instruct|Qwen--Qwen2.5-1.5B-Instruct"
ONLY=${ONLY:-}   # restrict to these mutant names (space-separated)
want() { [ -z "$ONLY" ] || [[ " $ONLY " == *" $1 "* ]]; }
mkdir -p "$OUT" $WORK/logs/mutants
run() { local o=$1; shift; [ -f "$o.ok" ] && return 0; rm -f "$o"
        if "$@"; then touch "$o.ok"; else echo "FAILED $o" >&2; fi; }
case $1 in
mlx)
  for mut in $($PY $MUT/mlx_mutants.py list | cut -d' ' -f1); do
    want $mut || continue
    ov=$WORK/mut/mlx/$mut; mkdir -p $ov
    $PY $MUT/mlx_mutants.py apply $mut $ov > /dev/null || { echo "FAILED apply $mut" >&2; continue; }
    echo "$CONFIGS" | while IFS='|' read m d t; do
      q=q8; o=$OUT/mlx_${mut}_${m}_$q.jsonl
      run $o env PYTHONPATH=$ov $PY -W ignore $HERE/run_mlx.py --model $WORK/models/mlx/$m-$q \
        --draft $WORK/models/mlx/$d-$q --prompts $P --relations src,rep,batch,prefix,chunk,spec,cont \
        --pids $EVAL --out $o --tag "mut/mlx/$mut/$m/$q"
    done
  done ;;
llama)
  T=$WORK/llama.cpp-mut
  [ -z "$(git -C $T status --short --untracked-files=no)" ] || { echo "llama.cpp-mut is not pristine" >&2; exit 1; }
  cur=""
  trap '[ -n "$cur" ] && $PY $MUT/llamacpp_mutants.py restore $cur $T' EXIT
  for mut in $($PY $MUT/llamacpp_mutants.py list | cut -d' ' -f1); do
    want $mut || continue
    todo=0
    while IFS='|' read m d t; do [ -f $OUT/llamacpp_${mut}_${m}_Q8_0.jsonl.ok ] || todo=1; done <<< "$CONFIGS"
    [ $todo = 1 ] || continue
    $PY $MUT/llamacpp_mutants.py apply $mut $T || { echo "FAILED apply $mut" >&2; continue; }
    cur=$mut
    if cmake --build $T/build -j 18 --target llama-server > $WORK/logs/mutants/build_$mut.log 2>&1; then
      while IFS='|' read m d t; do
        q=Q8_0; o=$OUT/llamacpp_${mut}_${m}_$q.jsonl
        run $o $PY -W ignore $HERE/run_llamacpp.py --gguf $WORK/models/gguf/$m-$q.gguf \
          --draft $WORK/models/gguf/$d-$q.gguf --hf-tokenizer $(tokdir $t) --prompts $P \
          --relations src,rep,batch,prefix,chunk,spec,cont,backend --pids $EVAL --out $o \
          --server-bin $T/build/bin/llama-server --log $WORK/logs/mutants/llamacpp_${mut}_${m}.log \
          --tag "mut/llamacpp/$mut/$m/$q"
      done <<< "$CONFIGS"
    else
      echo "FAILED build $mut (see logs/mutants/build_$mut.log)" >&2
    fi
    $PY $MUT/llamacpp_mutants.py restore $mut $T; cur=""
  done
  # leave a pristine binary behind
  cmake --build $T/build -j 18 --target llama-server > $WORK/logs/mutants/build_pristine.log 2>&1 ;;
*) echo "usage: run_mutants.sh mlx|llama" >&2; exit 2 ;;
esac
echo "DONE mutants $1"
