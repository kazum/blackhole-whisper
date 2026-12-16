#!/bin/bash
# dev_batch.sh <seconds> "<command in the container, cwd /tt; no quotes or pipes inside: put them in a script>"
# Runs one device job while holding the device lock, with a health check of the card BEFORE and AFTER it (host side):
#   - card unhealthy before the job (somebody else's job left it stuck): reset, check again; still unhealthy: the job
#     is not run;
#   - time-out, or card unhealthy after the job: reset before the lock is released, and say so - the results of
#     this job are then suspect (inner time-outs of a batch script hide a hang from the exit code, the health check
#     does not).
# Exit status: the job's exit status when it is not 0 (124 or 137 = time-out); 0 only if the job exited 0 AND the card
# was healthy after it; 3 = card unhealthy before the job even after a reset (job not run); 4 = job exited 0 but the
# card was unhealthy after it. Prints "GUARD ..." lines, the last one "GUARD OK" or "GUARD FAILED (...)".
# The job's time-out runs inside the container with -k (TERM, then KILL 15 s later). Before the job, processes that
# have been running in the container for more than 3 hours are reported (not counting PID 1 and the container's own
# `sleep infinity` under PID 1, which with --init is not PID 1 itself). They are killed only when TT_KILL_STALE=1 is
# set: that is meant for a container that runs nothing but these jobs (during development an orphaned check once grew
# to 190 GB there); in a container with other long-running work leave it unset.
# Environment: TT_CONTAINER (default ttw), TT_DEVICE_LOCK (default <repo>/.device.lock; every checkout that uses the
# same card must use the same lock file), TT_SMI (default the tt-smi of ~/.tenstorrent-venv if present, else tt-smi
# from PATH), TT_KILL_STALE (see above).
T=$1; shift
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
export TT_CONTAINER=${TT_CONTAINER:-ttw} TT_KILL_STALE=${TT_KILL_STALE:-0}
SMI0=$HOME/.tenstorrent-venv/bin/tt-smi; [ -x "$SMI0" ] || SMI0=tt-smi; export TT_SMI=${TT_SMI:-$SMI0}
flock "${TT_DEVICE_LOCK:-$ROOT/.device.lock}" bash -c '
health() { docker exec -e HF_HUB_OFFLINE=1 "$TT_CONTAINER" bash -c "cd /tt && timeout 120 python3 /work/tt_health.py 2>&1 | grep -E \"HEALTH|Error|FATAL\" | tail -1"; }
reset() { timeout 300 "$TT_SMI" -r 0 2>&1 | tail -1; }
st=$(docker exec "$TT_CONTAINER" ps -eo pid=,ppid=,etimes=,stat=,args= | awk '"'"'$1 != 1 && $4 !~ /^Z/ && $3 > 10800 && !($2 == 1 && NF == 6 && $5 == "sleep" && $6 == "infinity") {print $1}'"'"' | tr "\n" " ")
if [ -n "$st" ]; then
  if [ "$TT_KILL_STALE" = 1 ]; then
    echo "GUARD stray processes older than 3 h in the container, killing (TT_KILL_STALE=1): $(docker exec "$TT_CONTAINER" ps -o pid=,etimes=,rss=,args= -p $st | cut -c1-200 | tr "\n" ";")"; docker exec "$TT_CONTAINER" kill -9 $st
  else
    echo "GUARD processes older than 3 h in the container (not killed; TT_KILL_STALE=1 would kill them): $(docker exec "$TT_CONTAINER" ps -o pid=,etimes=,rss=,args= -p $st | cut -c1-200 | tr "\n" ";")"
  fi
fi
h=$(health)
case "$h" in
  *"HEALTH OK"*) ;;
  *) echo "GUARD card unhealthy before the job ($h): resetting"; reset; h=$(health); echo "GUARD after reset: $h"
     case "$h" in *"HEALTH OK"*) ;; *) echo "GUARD FAILED (card unhealthy before the job, job not run)"; exit 3;; esac;;
esac
docker exec -e HF_HUB_OFFLINE=1 "$TT_CONTAINER" bash -c "cd /tt && timeout -k 15 '"$T"' $*"
rc=$?
case $rc in 124|137) echo "GUARD exit $rc (time-out after '"$T"' s)";; *) echo "GUARD exit $rc";; esac
h=$(health)
case "$h" in
  *"HEALTH OK"*) echo "GUARD card healthy after the job"; ok=1;;
  *) echo "GUARD card UNHEALTHY after the job ($h): the results of this job are suspect; resetting"; reset; echo "GUARD after reset: $(health)"; ok=0;;
esac
if [ $rc -ne 0 ]; then echo "GUARD FAILED (job exit $rc)"; exit $rc; fi
if [ $ok -ne 1 ]; then echo "GUARD FAILED (card unhealthy after the job)"; exit 4; fi
echo "GUARD OK"; exit 0
' _ "$@"
