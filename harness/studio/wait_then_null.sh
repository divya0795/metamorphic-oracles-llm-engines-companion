#!/bin/bash
# Runs ON DIVYA'S MAC STUDIO. Waits until no other session's job is running (any python,
# llama-server, mlx_lm or cmake process, or any caffeinate wrapping a command), at two checks
# 10 minutes apart; then runs harness/run_null_replicate.sh under caffeinate -s -i.
# Progress: ~/idea4101/null_queue.log; DONE/FAILED written there at the end.
# Start: nohup bash -c 'exec -a idea4101null-wait bash ~/idea4101/companion/harness/studio/wait_then_null.sh' &
LOG=$HOME/idea4101/null_queue.log; H=$HOME/idea4101/companion/harness
log() { echo "$(date '+%m-%d %H:%M') $*" >> "$LOG"; }
others() {
  ps -Ao pid=,command= | grep -v idea4101null | grep -v -E 'grep|ps -Ao' |
    grep -E 'python|llama-server|mlx_lm|cmake|caffeinate -[a-z]+ [^-]' | grep -v -E '^ *[0-9]+ caffeinate -[a-z]+$'
}
gone=0
while [ $gone -lt 2 ]; do
  o=$(others)
  if [ -z "$o" ]; then gone=$((gone+1)); st=free; else gone=0; st="busy: $(echo "$o" | head -2 | cut -c1-90 | tr '\n' ';')"; fi
  log "$st gone=$gone load=$(sysctl -n vm.loadavg)"
  [ $gone -lt 2 ] && sleep 600
done
log LAUNCH
caffeinate -u -t 5
exec -a idea4101null-run caffeinate -s -i bash $H/run_null_replicate.sh >> $HOME/idea4101/null_run.log 2>&1 &
pid=$!; wait $pid; rc=$?
if grep -q 'DONE null replicate' $HOME/idea4101/null_run.log && ! grep -q FAILED $HOME/idea4101/null_run.log; then log "DONE rc=$rc"; else log "FAILED rc=$rc (see null_run.log)"; fi
