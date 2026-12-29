#!/bin/bash
# Runs ON THE MAC STUDIO. Resumes the clean runs after the 2026-12-24 empty-draft-array failure:
# SmolLM2-360M finished on both engines; this runs the two Qwen models on the GPU (MLX and
# llama.cpp side by side), then the MLX CPU shards from scratch, then ~/idea4101/next.sh if present.
# Progress: ~/idea4101/queue.log. Start: caffeinate -i nohup ~/idea4101/resume_clean.sh &
WORK=$HOME/idea4101-work; H=$HOME/idea4101/companion/harness; LOG=$HOME/idea4101/queue.log
log() { echo "$(date '+%m-%d %H:%M') $*" >> "$LOG"; }
cd "$WORK" || exit 1
export PATH=$WORK/venv/bin:$PATH
log "resume: Qwen2.5-0.5B + Qwen2.5-1.5B on GPU"
ONLY="Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct" $H/run_clean.sh mlx >> logs/clean_mlx.log 2>&1 & p1=$!
ONLY="Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct" $H/run_clean.sh llamacpp >> logs/clean_llamacpp.log 2>&1 & p2=$!
wait $p1 && log "clean mlx finished" || log "clean mlx exited non-zero (see logs/clean_mlx.log)"
wait $p2 && log "clean llamacpp finished" || log "clean llamacpp exited non-zero (see logs/clean_llamacpp.log)"
rm -f results/clean/mlxcpu_*.jsonl
for s in 0 1 2 3; do $H/run_clean.sh mlxcpu $s 4 > logs/clean_mlxcpu_$s.log 2>&1 & done
wait
log "clean mlxcpu finished ($(cat results/clean/mlxcpu_*.jsonl | wc -l | tr -d ' ') records)"
if [ -x $HOME/idea4101/next.sh ]; then log "next.sh start"; $HOME/idea4101/next.sh; log "next.sh exit=$?"; fi
log DONE
