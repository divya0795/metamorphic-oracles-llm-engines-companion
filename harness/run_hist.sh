#!/usr/bin/env bash
# Historical replays (RQ3). Each real bug runs on its buggy parent and on its fix, with the same
# models, prompts (CORE subset: calibration + evaluation pids) and settings. The margin oracle's
# epsilon is calibrated on the FIX tree's calibration pairs; detection is read on the bug tree's
# evaluation pairs and false alarms on the fix tree's evaluation pairs.
#   run_hist.sh mlx     A1 (spec decoding + repetition penalty), A5 (batch late join + penalty)
#   run_hist.sh llama   B1 (Metal FA vec kernel, f16, -fa on), B5 (CPU I8MM row split, Q8_0, 5 threads)
# Trees: $WORK/hist/A1_{bug,fix}, A5_{bug,fix,rel} (pip --target overlays of mlx-lm, put first on PYTHONPATH)
#        $WORK/hist/llama/B1_{bug,fix,fix2}, B5_{bug,fix} (built by legacy/build_legacy.sh)
# Resumable: a finished output gets a .ok marker and is skipped on a rerun.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK=${WORK:-$HOME/idea4101-work}; PY=$WORK/venv/bin/python
OUT=${OUT:-$WORK/results/hist}; P=$HERE/../data/prompts.jsonl
HF=$HOME/.cache/huggingface/hub
tokdir() { ls -d $HF/models--$1/snapshots/* | head -1; }
CORE=$($PY -c "print(','.join(str(i) for i in range(240) if i % 30 < 5 or 10 <= i % 30 < 20))")
mkdir -p "$OUT"
# run <out> <command...>: skip if <out>.ok exists, else start from an empty file
run() { local o=$1; shift; [ -f "$o.ok" ] && return 0; rm -f "$o"
        if "$@"; then touch "$o.ok"; else echo "FAILED $o" >&2; fi; }
case $1 in
mlx)
  for v in bug fix; do
    # A1: draft vs no-draft with a repetition penalty; the bug hides the prompt from the
    # processor's history in speculative decoding only.
    for pair in "SmolLM2-360M-Instruct|SmolLM2-135M-Instruct" "Qwen2.5-1.5B-Instruct|Qwen2.5-0.5B-Instruct"; do
      m=${pair%|*}; d=${pair#*|}
      for q in q8 q4; do
        o=$OUT/A1_${v}_${m}_$q.jsonl
        run $o env PYTHONPATH=$WORK/hist/A1_$v $PY -W ignore $HERE/run_mlx.py --model $WORK/models/mlx/$m-$q \
          --draft $WORK/models/mlx/$d-$q --prompts $P --relations src,rep,spec --pids $CORE \
          --rep-penalty 1.3 --out $o --tag "hist/A1/$v/$m/$q"
      done
    done
  done
  # A5: a request with a processor joins a batch after a plain request finishes (odd pids);
  # the bug leaves the finished row's empty processor list in place, so the joining request's
  # penalty lands on another row. Three trees: bug (b09d076f), fix commit (e2f2fb2a) and
  # rel = the mlx-lm 0.32.0 PyPI release, the first release with the fix. The fix commit
  # stores "no processors" as None and crashes when a row with a processor joins rows without
  # one (guarded by `if processors:` in 0.32.0), so rel is the false-alarm reference.
  for v in bug fix rel; do
    for m in SmolLM2-360M-Instruct Qwen2.5-0.5B-Instruct; do
      for q in q8 q4; do
        o=$OUT/A5_${v}_${m}_$q.jsonl
        run $o env PYTHONPATH=$WORK/hist/A5_$v $PY -W ignore $HERE/run_mlx.py --model $WORK/models/mlx/$m-$q \
          --prompts $P --relations src,rep,batch --pids $CORE --rep-penalty 1.3 --out $o \
          --tag "hist/A5/$v/$m/$q"
      done
    done
  done ;;
llama)
  L=$HERE/legacy/run_legacy.py
  # B1: the PR's own repro model and setting (Qwen2.5-1.5B f16, flash attention on). The fix took
  # two commits: bb38cdd8 (#10232, F32 accumulation) still gives NaN logits with -fa on M3 and M5
  # (checked with that tree's own llama-cli); b0cefea58 (#10247, more precise Q*K) completes it.
  # Trees: bug (f018acba), fix (bb38cdd8, partial), fix2 (b0cefea58, the false-alarm reference).
  for v in bug fix fix2; do
    o=$OUT/B1_${v}_Qwen2.5-1.5B-Instruct_f16.jsonl
    run $o $PY -W ignore $L --tree $WORK/hist/llama/B1_$v --gguf $WORK/models/gguf/Qwen2.5-1.5B-Instruct-f16.gguf \
      --hf-tokenizer $(tokdir Qwen--Qwen2.5-1.5B-Instruct) --prompts $P --pids $CORE --fa 1 --threads 6 \
      --out $o --tag "hist/B1/$v/Qwen2.5-1.5B-Instruct/f16"
  done
  for v in bug fix; do
    # B5: an odd thread count gives some threads an odd row slice in the I8MM 2-row path
    for mt in "SmolLM2-360M-Instruct|HuggingFaceTB--SmolLM2-360M-Instruct" "Qwen2.5-0.5B-Instruct|Qwen--Qwen2.5-0.5B-Instruct" \
              "Qwen2.5-1.5B-Instruct|Qwen--Qwen2.5-1.5B-Instruct"; do
      m=${mt%|*}; t=${mt#*|}
      o=$OUT/B5_${v}_${m}_Q8_0.jsonl
      run $o $PY -W ignore $L --tree $WORK/hist/llama/B5_$v --gguf $WORK/models/gguf/$m-Q8_0.gguf \
        --hf-tokenizer $(tokdir $t) --prompts $P --pids $CORE --fa 0 --threads 5 \
        --out $o --tag "hist/B5/$v/$m/Q8_0"
    done
  done ;;
*) echo "usage: run_hist.sh mlx|llama" >&2; exit 2 ;;
esac
echo "DONE hist $1"
