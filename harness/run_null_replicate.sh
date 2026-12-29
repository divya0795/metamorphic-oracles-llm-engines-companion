#!/usr/bin/env bash
# Clean-versus-clean replicate for llama.cpp (reviewer item M8 / R2-m12), added 2026-12-28.
# A "null mutant": the mutant protocol of run_mutants.sh (evaluation pids of the core subset,
# every relation, Q8_0, both configurations) run on the PRISTINE llama.cpp-mut build of the
# same commit a1798caa. Scored like a mutant against the clean campaign by null_replicate.py,
# it adds identical-code builds of the nondeterministic server beside L08 on Qwen.
# Output: $WORK/results/null/llamacpp_L00_null_<model>_Q8_0.jsonl (+ .ok); resumable.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK=${WORK:-$HOME/idea4101-work}; PY=$WORK/venv/bin/python
export PATH=$WORK/venv/bin:$PATH   # cmake comes from the venv (pip cmake), as in wait_then_run.sh
OUT=${OUT:-$WORK/results/null}; P=$HERE/../data/prompts.jsonl
HF=$HOME/.cache/huggingface/hub; T=$WORK/llama.cpp-mut
tokdir() { ls -d $HF/models--$1/snapshots/* | head -1; }
EVAL=$($PY -c "print(','.join(str(i) for i in range(240) if 10 <= i % 30 < 20))")
CONFIGS="SmolLM2-360M-Instruct|SmolLM2-135M-Instruct|HuggingFaceTB--SmolLM2-360M-Instruct
Qwen2.5-1.5B-Instruct|Qwen2.5-0.5B-Instruct|Qwen--Qwen2.5-1.5B-Instruct"
mkdir -p "$OUT" $WORK/logs/null
[ -z "$(git -C $T status --short --untracked-files=no)" ] || { echo "llama.cpp-mut is not pristine" >&2; exit 1; }
[ "$(git -C $T rev-parse --short=8 HEAD)" = a1798caa ] || { echo "llama.cpp-mut is not at a1798caa" >&2; exit 1; }
cmake --build $T/build -j 18 --target llama-server > $WORK/logs/null/build.log 2>&1 || { echo "build failed" >&2; exit 1; }
{ echo "date: $(date '+%F %T')"; echo "commit: $(git -C $T rev-parse HEAD)"
  shasum -a 256 $T/build/bin/llama-server $WORK/llama.cpp/build/bin/llama-server
  ls -l $T/build/bin/libllama*.dylib $T/build/bin/libggml*.dylib 2>/dev/null; } > $OUT/PROVENANCE.txt
while IFS='|' read m d t; do
  q=Q8_0; o=$OUT/llamacpp_L00_null_${m}_$q.jsonl
  [ -f $o.ok ] && continue; rm -f $o
  if $PY -W ignore $HERE/run_llamacpp.py --gguf $WORK/models/gguf/$m-$q.gguf \
      --draft $WORK/models/gguf/$d-$q.gguf --hf-tokenizer $(tokdir $t) --prompts $P \
      --relations src,rep,batch,prefix,chunk,spec,cont,backend --pids $EVAL --out $o \
      --server-bin $T/build/bin/llama-server --log $WORK/logs/null/llamacpp_L00_null_${m}.log \
      --tag "mut/llamacpp/L00_null/$m/$q"; then touch $o.ok; else echo "FAILED $o" >&2; fi
done <<< "$CONFIGS"
echo "DONE null replicate"
