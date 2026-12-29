#!/bin/bash
# Runs ON THE MAC STUDIO (M5 Max, 36 GB). Waits until Idea_4002's rescore has finished cleanly
# (last FINISHED line in ~/idea4002/wait.log says exit=0, written after its LAUNCH) and no
# idea4001/idea4002 job is running, at two checks 10 min apart; then sets up Idea_4101 and runs
# the clean-build experiments. A failed 4002 rescore holds the queue until a later clean finish.
# Progress: ~/idea4101/queue.log. Start: caffeinate -i nohup ~/idea4101/wait_then_run.sh &
WORK=$HOME/idea4101-work; H=$HOME/idea4101/companion/harness; LOG=$HOME/idea4101/queue.log
log() { echo "$(date '+%m-%d %H:%M') $*" >> "$LOG"; }
die() { log "FAILED: $*"; exit 1; }

idea4002_done() {
  local last; last=$(grep -E 'LAUNCH|FINISHED' ~/idea4002/wait.log 2>/dev/null | tail -1)
  case $last in *"FINISHED exit=0"*) return 0 ;; esac; return 1
}
gone=0
while [ $gone -lt 2 ]; do
  if idea4002_done && ! pgrep -f '[i]dea4002/|[i]dea4001/|[r]un_seeds' >/dev/null; then
    gone=$((gone+1)); st=free
  else
    gone=0; st=busy
    grep -E 'LAUNCH|FINISHED' ~/idea4002/wait.log 2>/dev/null | tail -1 | grep -q 'FINISHED exit=[1-9]' && st="busy (4002 rescore failed; holding)"
  fi
  [ -f $HOME/idea4101/models.ok ] || st="$st, models still copying"
  [ -f $HOME/idea4101/models.ok ] || gone=0
  log "idea4002=$st gone=$gone load=$(sysctl -n vm.loadavg)"
  [ $gone -lt 2 ] && sleep 600
done
log LAUNCH

# --- setup: Python env (pinned), then engines built for this chip -------------------------
cd "$WORK" || die "no $WORK"
if [ ! -x venv/bin/python ]; then
  ~/.local/bin/uv venv venv --python 3.12 >> logs/setup.log 2>&1 || die "uv venv"
  ~/.local/bin/uv pip install --python venv/bin/python -r ~/idea4101/req4101.txt >> logs/setup.log 2>&1 || die "pip install"
fi
export PATH=$WORK/venv/bin:$PATH
log "setup: venv ok ($(venv/bin/python -c 'import mlx.core as m, mlx_lm; print(m.__version__, mlx_lm.__version__)'))"
for t in llama.cpp llama.cpp-mut; do
  cmake -S $t -B $t/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF >> logs/setup.log 2>&1 || die "cmake $t"
  cmake --build $t/build -j 18 --target llama-server >> logs/setup.log 2>&1 || die "build $t"
done
log "setup: llama-server built (main + mutant tree)"
for t in hist/llama/B1_bug hist/llama/B1_fix hist/llama/B5_bug hist/llama/B5_fix; do
  bash $H/legacy/build_legacy.sh $WORK/$t >> logs/setup.log 2>&1 || die "legacy $t"
done
log "setup: legacy mr_greedy built (B1, B5)"

# --- clean runs: MLX and llama.cpp side by side on the GPU, then MLX on CPU (4 shards) ------
mkdir -p results/clean
$H/run_clean.sh mlx > logs/clean_mlx.log 2>&1 & p1=$!
$H/run_clean.sh llamacpp > logs/clean_llamacpp.log 2>&1 & p2=$!
wait $p1 || log "clean mlx exited non-zero (see logs/clean_mlx.log)"
log "clean mlx finished"
wait $p2 || log "clean llamacpp exited non-zero (see logs/clean_llamacpp.log)"
log "clean llamacpp finished"
for s in 0 1 2 3; do $H/run_clean.sh mlxcpu $s 4 > logs/clean_mlxcpu_$s.log 2>&1 & done
wait
log "clean mlxcpu finished"

# --- later phases (mutants, historical replays) are added as ~/idea4101/next.sh -------------
if [ -x $HOME/idea4101/next.sh ]; then log "next.sh start"; $HOME/idea4101/next.sh; log "next.sh exit=$?"; fi
log DONE
