#!/bin/bash
# Runs ON THE MAC STUDIO. Phase 2 of Idea_4101: historical replays, then mutation analysis.
# Waits until no other session's job runs there (no python / llama.cpp / mlx_lm process outside
# idea4101, and no other session's pipeline script such as Idea_4102's studio_pipeline.sh), at two
# checks 10 min apart. Other sessions' *waiters* are not counted, so two queues cannot deadlock.
# Progress: ~/idea4101/queue.log. Start: nohup caffeinate -i ~/idea4101/wait_then_phase2.sh &
WORK=$HOME/idea4101-work; H=$HOME/idea4101/companion/harness; LOG=$HOME/idea4101/queue.log
log() { echo "$(date '+%m-%d %H:%M') $*" >> "$LOG"; }
busy() {
  ps -Ao command | grep -iE '[p]ython|[l]lama-(server|cli|bench|perplexity)|[m]lx_lm|[s]tudio_pipeline|[r]un_e1|[r]un_seeds' \
    | grep -v idea4101 | head -3 | cut -c1-100 | tr '\n' ';'
}
log "phase 2 queued (replays + mutants)"
gone=0
while [ $gone -lt 2 ]; do
  b=$(busy)
  if [ -z "$b" ]; then gone=$((gone+1)); st=free; else gone=0; st="busy: $b"; fi
  log "phase2 wait gone=$gone load=$(sysctl -n vm.loadavg) $st"
  [ $gone -lt 2 ] && sleep 600
done
log "phase 2 LAUNCH"
cd "$WORK" || { log "FAILED: no $WORK"; exit 1; }
export PATH=$WORK/venv/bin:$PATH
mkdir -p logs

$H/run_hist.sh mlx > logs/hist_mlx.log 2>&1 & p1=$!
$H/run_hist.sh llama > logs/hist_llama.log 2>&1 & p2=$!
wait $p1; log "hist mlx exit $? ($(cat results/hist/A*.jsonl 2>/dev/null | wc -l | tr -d ' ') records)"
wait $p2; log "hist llama exit $? ($(cat results/hist/B*.jsonl 2>/dev/null | wc -l | tr -d ' ') records)"

$H/run_mutants.sh mlx > logs/mutants_mlx.log 2>&1 & p1=$!
$H/run_mutants.sh llama > logs/mutants_llama.log 2>&1 & p2=$!
wait $p1; log "mutants mlx exit $? ($(ls results/mutants/mlx_*.ok 2>/dev/null | wc -l | tr -d ' ')/28 runs ok)"
wait $p2; log "mutants llama exit $? ($(ls results/mutants/llamacpp_*.ok 2>/dev/null | wc -l | tr -d ' ')/16 runs ok)"
grep -h FAILED logs/hist_*.log logs/mutants_*.log 2>/dev/null | head -20 | while read l; do log "  $l"; done
log "phase 2 DONE"
