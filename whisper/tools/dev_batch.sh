#!/bin/bash
# dev_batch.sh <seconds> "<command in the container, cwd /tt; no quotes or pipes inside: put them in a script>"
# Runs one device job while holding the device lock, with a health check of the card BEFORE and AFTER it (host side):
#   - card unhealthy before the job (somebody else's job left it stuck): reset first, then run;
#   - time-out, or card unhealthy after the job: reset before the lock is released, and say so - the results of
#     this job are then suspect (inner time-outs of a batch script hide a hang from the exit code, the health check
#     does not).
# Prints "GUARD ..." lines; look for "GUARD card healthy after the job" before trusting the job's output.
# The job's time-out runs inside the container with -k (TERM, then KILL 15 s later). Before the job, processes that
# have been running in the container for more than 3 hours are reported and killed (no legitimate job is that long;
# 2026-12-13: an orphaned check grew to 190 GB there); the container's own idle process, `sleep infinity` under PID 1, is
# exempt: with --init it is not PID 1 itself).
# Environment: TT_CONTAINER (default ttw), TT_DEVICE_LOCK (default <repo>/.device.lock), TT_SMI (default the tt-smi of
# ~/.tenstorrent-venv if present, else tt-smi from PATH).
T=$1; shift
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
export TT_CONTAINER=${TT_CONTAINER:-ttw}
SMI0=$HOME/.tenstorrent-venv/bin/tt-smi; [ -x "$SMI0" ] || SMI0=tt-smi; export TT_SMI=${TT_SMI:-$SMI0}
flock "${TT_DEVICE_LOCK:-$ROOT/.device.lock}" bash -c '
health() { docker exec -e HF_HUB_OFFLINE=1 "$TT_CONTAINER" bash -c "cd /tt && timeout 120 python3 /work/tt_health.py 2>&1 | grep -E \"HEALTH|Error|FATAL\" | tail -1"; }
reset() { timeout 300 "$TT_SMI" -r 0 2>&1 | tail -1; }
st=$(docker exec "$TT_CONTAINER" ps -eo pid=,ppid=,etimes=,stat=,args= | awk '"'"'$1 != 1 && $4 !~ /^Z/ && $3 > 10800 && !($2 == 1 && NF == 6 && $5 == "sleep" && $6 == "infinity") {print $1}'"'"' | tr "\n" " ")
if [ -n "$st" ]; then echo "GUARD stray processes older than 3 h in the container, killing: $(docker exec "$TT_CONTAINER" ps -o pid=,etimes=,rss=,args= -p $st | cut -c1-200 | tr "\n" ";")"; docker exec "$TT_CONTAINER" kill -9 $st; fi
h=$(health)
case "$h" in *"HEALTH OK"*) ;; *) echo "GUARD card unhealthy before the job ($h): resetting"; reset; echo "GUARD after reset: $(health)";; esac
docker exec -e HF_HUB_OFFLINE=1 "$TT_CONTAINER" bash -c "cd /tt && timeout -k 15 '"$T"' $*"
rc=$?
echo "GUARD exit $rc"
h=$(health)
case "$h" in
  *"HEALTH OK"*) echo "GUARD card healthy after the job";;
  *) echo "GUARD card UNHEALTHY after the job ($h): the results of this job are suspect; resetting"; reset; echo "GUARD after reset: $(health)";;
esac
' _ "$@"
