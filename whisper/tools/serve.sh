#!/bin/bash
# serve.sh start|stop|status|run|wait-ready [server options]   -   the transcription server (whisper/serve.py) in the container
#
#   tools/serve.sh start [--host 127.0.0.1] [--port 9000] [--language en] [--default-mode auto] [--max-audio-s 14400] ...
#       Waits for the device lock (the one tools/dev_batch.sh takes) and holds it for the server's whole life, starts
#       serve.py inside the container, waits until GET /health says "ok" and prints how long that took. Refuses to
#       start when a server (or a start waiting for the lock) is already there. Options go to serve.py unchanged;
#       --host / --port are also used to poll /health. Set ASR_API_KEY in the environment to require a bearer
#       token (passed to the container by name, never on a command line).
#   tools/serve.sh stop     SIGTERM to the server INSIDE the container (it finishes the running request and closes
#                           the device), waits until it is gone and the lock is free, ends a left-over prep helper
#                           (tt_asr_prep_helper), then checks the card's health.
#                           A `run` that has no server yet (waiting for docker / the lock / the check) gets SIGTERM.
#   tools/serve.sh status   process, lock holder and /health.
#   tools/serve.sh run [server options]   foreground mode for a supervisor (systemd: tools/serve_unit.sh). Refuses
#       when a server is running or starting; waits for the docker daemon, starts the container if it exists but is
#       stopped; takes the device lock, checks the card (tt_health.py, as dev_batch.sh) and resets it once if it is
#       not healthy; then runs serve.py in the foreground. Output goes to stdout and is appended to the log.
#       SIGTERM / SIGINT: the server is stopped inside the container. Exit status = the server's (0 after a clean
#       stop); 75 = card unhealthy after a reset, 78 = no such container, 1 = other start-up failure.
#   tools/serve.sh wait-ready [server options]   polls /health until "ok" (exit 0); exit 1 when the server reports
#       "failed", when neither a server nor a `run` / `start` holder is left, or TT_SERVE_START_WAIT s after the
#       server process appeared. For ExecStartPost: with $MAINPID set (by systemd) only the server started by that
#       `run` counts (its environment carries TT_SERVE_RUN_PID), and the check fails once that process has ended.
#       SIGTERM / SIGINT: exit 0 (a stop during start-up).
#
# Environment: TT_CONTAINER (default ttw), TT_DEVICE_LOCK (default <repo root>/.device.lock), TT_WORK (serve.py's
# directory in the container, default /work), TT_SERVE_LOG (host log file, default
# <repo root>/whisper/out/serve.log), TT_SERVE_LOCK_WAIT (s to wait for the lock, default 3600),
# TT_SERVE_START_WAIT (s to wait for "ok" once started, default 1800), TT_SERVE_STOP_WAIT (default 120);
# run only: TT_SERVE_DOCKER_WAIT (s to wait for the docker daemon, default 300), TT_SERVE_PRECHECK (0 skips the card
# check), TT_SMI (default the tt-smi of ~/.tenstorrent-venv if present, else tt-smi from PATH).
# The pid file in the container is /tmp/tt_asr_serve.pid (truncated on stop, never deleted).
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
C=${TT_CONTAINER:-ttw}
LOCK=${TT_DEVICE_LOCK:-$ROOT/.device.lock}
WORK=${TT_WORK:-/work}
LOG=${TT_SERVE_LOG:-$ROOT/whisper/out/serve.log}
LOCK_WAIT=${TT_SERVE_LOCK_WAIT:-3600}
START_WAIT=${TT_SERVE_START_WAIT:-1800}
STOP_WAIT=${TT_SERVE_STOP_WAIT:-120}
DOCKER_WAIT=${TT_SERVE_DOCKER_WAIT:-300}
SMI0=$HOME/.tenstorrent-venv/bin/tt-smi; [ -x "$SMI0" ] || SMI0=tt-smi; SMI=${TT_SMI:-$SMI0}
TAG=tt_asr_serve.pid          # literal; also identifies the host-side lock holder's command line
# the server's audio-prep helper (prep_helper.py) carries the literal tag tt_asr_prep_helper on its command line; a
# helper left behind by a killed server is ended by stop / run (it also exits by itself when its stdin closes)
end_helpers() { docker exec "$C" pkill -TERM -f tt_asr_prep_helper 2>/dev/null && echo "serve.sh: ended a stale prep helper"; true; }

cmd=${1:-}; shift
host=127.0.0.1; port=9000
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    --port) port=${args[$((i + 1))]};; --port=*) port=${args[$i]#--port=};;
    --host) host=${args[$((i + 1))]};; --host=*) host=${args[$i]#--host=};;
  esac
done
case "$host" in 0.0.0.0|::|"") phost=127.0.0.1;; *) phost=$host;; esac
URL="http://$phost:$port/health"

# pid of the server in the container if it is running (and really is serve.py), else empty
srv_pid() {
  docker exec "$C" bash -c 'p=$(cat /tmp/tt_asr_serve.pid 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && grep -q serve.py /proc/$p/cmdline 2>/dev/null && echo $p' 2>/dev/null
}
# host-side holders: the flock of `start` (command line "flock ... docker exec ... tt_asr_serve.pid") and the
# top-level process of every `serve.sh run` (subshells of a run have the same command line: only those whose parent
# is not a run are listed; the calling run itself is left out)
run_pids() {
  ps -eo pid=,ppid=,args= | awk -v me="$$" '$3 ~ /(^|\/)bash$/ && $4 ~ /(^|\/)serve\.sh$/ && $5 == "run" {par[$1] = $2}
    END {for (p in par) if (!(par[p] in par) && p != me) print p}'
}
holder_pids() { { pgrep -f "^flock .*docker exec .*$TAG"; run_pids; } | tr '\n' ' '; }
lock_free() { flock -n "$LOCK" true; }
health() { curl -s -m 5 "$URL"; }
# card check exactly as dev_batch.sh does it (caller holds the lock)
card_health() { docker exec -e HF_HUB_OFFLINE=1 "$C" bash -c "cd /tt && timeout 120 python3 $WORK/tt_health.py 2>&1 | grep -E \"HEALTH|Error|FATAL\" | tail -1"; }
card_reset() { timeout 300 "$SMI" -r 0 2>&1 | tail -1; }

case "$cmd" in
start)
  p=$(srv_pid); h=$(holder_pids)
  if [ -n "$p" ] || [ -n "$h" ]; then
    echo "serve.sh: a server is already running or starting (container pid ${p:--}, lock holder ${h:--}); not starting"; exit 1
  fi
  if health >/dev/null; then echo "serve.sh: something already answers on $URL; not starting"; exit 1; fi
  mkdir -p "$(dirname "$LOG")"
  q=""; [ $# -gt 0 ] && q=$(printf '%q ' "$@")
  echo "=== serve.sh start $(date '+%F %T') args: $*" >> "$LOG"
  t0=$(date +%s.%N)
  # the lock holder: flock (waits for the lock, holds it while its child lives) -> docker exec client, attached to
  # the server process for its whole life. The pid file is written only once the lock is held.
  setsid nohup flock -w "$LOCK_WAIT" "$LOCK" docker exec -e HF_HUB_OFFLINE=1 -e ASR_API_KEY "$C" bash -c \
    "cd /tt && echo \$\$ > /tmp/$TAG && exec python3 $WORK/serve.py $q" >> "$LOG" 2>&1 < /dev/null &
  hp=$!
  echo "serve.sh: starting (lock holder pid $hp, log $LOG); waiting for the device lock and the warm-up"
  locked=""
  while :; do
    sleep 1
    now=$(date +%s.%N)
    if ! kill -0 $hp 2>/dev/null; then
      echo "serve.sh: start FAILED (lock not obtained within ${LOCK_WAIT} s, or the server exited); last log lines:"; tail -n 15 "$LOG"; exit 1
    fi
    if [ -z "$locked" ] && [ -n "$(srv_pid)" ]; then locked=$now; fi
    r=$(health)
    case "$r" in *'"status": "ok"'*)
      echo "serve.sh: ready on http://$phost:$port after $(echo "$now - $t0" | bc) s (lock wait $(echo "${locked:-$t0} - $t0" | bc) s); $r"
      exit 0;;
    *'"status": "failed"'*) echo "serve.sh: start-up failed: $r"; tail -n 15 "$LOG"; exit 1;;
    esac
    if [ -n "$locked" ] && [ "$(echo "$now - $locked > $START_WAIT" | bc)" = 1 ]; then
      echo "serve.sh: not ready after $START_WAIT s; stopping it"; "$0" stop "$@"; exit 1
    fi
  done;;
stop)
  p=$(srv_pid)
  if [ -z "$p" ]; then
    h=$(holder_pids)
    if [ -n "$h" ]; then echo "serve.sh: no server process; ending the waiting lock holder(s) $h"; kill $h; sleep 1; fi
    echo "serve.sh: no server running"; docker exec "$C" bash -c ': > /tmp/tt_asr_serve.pid' 2>/dev/null; end_helpers; exit 0
  fi
  t0=$(date +%s.%N)
  docker exec "$C" kill -TERM "$p"
  n=0
  while [ -n "$(srv_pid)" ]; do
    sleep 0.5; n=$((n + 1))
    if [ $n -gt $((STOP_WAIT * 2)) ]; then
      echo "serve.sh: server $p still running after $STOP_WAIT s: SIGKILL (device NOT closed cleanly; check / reset the card)"
      docker exec "$C" kill -KILL "$p"; sleep 2; break
    fi
  done
  n=0
  until lock_free; do sleep 0.5; n=$((n + 1)); [ $n -gt 60 ] && { echo "serve.sh: lock still held after the server ended"; break; }; done
  echo "serve.sh: server $p stopped after $(echo "$(date +%s.%N) - $t0" | bc) s; $(grep -E 'INFO (device closed|stopped)' "$LOG" | tail -n 2 | tr '\n' ' ')"
  docker exec "$C" bash -c ': > /tmp/tt_asr_serve.pid'
  end_helpers
  echo "serve.sh: card health: $(flock -w 600 "$LOCK" docker exec -e HF_HUB_OFFLINE=1 "$C" bash -c "cd /tt && timeout 120 python3 $WORK/tt_health.py 2>&1 | grep -E 'HEALTH|Error|FATAL' | tail -n 1")";;
status)
  p=$(srv_pid); h=$(holder_pids)
  echo "server pid in $C: ${p:-none}; lock holder on the host: ${h:-none}; lock $(lock_free && echo free || echo held)"
  r=$(health) && echo "health: $r" || echo "health: no answer on $URL"
  [ -n "$p" ] && docker exec "$C" ps -o pid=,etimes=,rss=,pcpu= -p "$p" | awk '{printf "process: pid %s, up %s s, rss %.0f MB, cpu %s%% (average over its life)\n", $1, $2, $3/1024, $4}'
  [ -n "$p" ];;
run)
  mkdir -p "$(dirname "$LOG")"
  exec > >(tee -a "$LOG") 2>&1          # stdout (journal) and the log file
  teep=$!
  trap 'exec >&- 2>&-; wait $teep 2>/dev/null' EXIT
  sigs=0; trap 'sigs=$((sigs + 1)); echo "serve.sh run: signal received"' TERM INT
  echo "=== serve.sh run $(date '+%F %T') pid $$ args: $*"
  h=$(holder_pids)
  if [ -n "$h" ]; then echo "serve.sh run: a server is already running or starting (lock holder ${h}); not starting"; exit 1; fi
  # the docker daemon (a user unit cannot be ordered after docker.service)
  t0=$(date +%s)
  until docker info >/dev/null 2>&1; do
    [ $sigs -gt 0 ] && { echo "serve.sh run: stop requested while waiting for docker"; exit 0; }
    if [ $(($(date +%s) - t0)) -ge "$DOCKER_WAIT" ]; then echo "serve.sh run: the docker daemon did not answer within $DOCKER_WAIT s"; exit 1; fi
    sleep 2
  done
  st=$(docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)
  if [ -z "$st" ]; then
    echo "serve.sh run: no container named '$C' (TT_CONTAINER); create it first (tools/make_container.sh). Not starting."; exit 78
  fi
  if [ "$st" != true ]; then
    echo "serve.sh run: container $C is not running: docker start"
    docker start "$C" >/dev/null || { echo "serve.sh run: docker start $C failed"; exit 1; }
  fi
  p=$(srv_pid)
  if [ -n "$p" ]; then echo "serve.sh run: a server is already running in $C (pid $p); not starting"; exit 1; fi
  if health >/dev/null; then echo "serve.sh run: something already answers on $URL; not starting"; exit 1; fi
  end_helpers
  # the device lock, held by this process (fd 9) and inherited by the server's docker exec client
  exec 9>>"$LOCK"
  t0=$(date +%s.%N)
  flock -w "$LOCK_WAIT" 9 &
  fp=$!
  wait $fp; rc=$?
  if [ $sigs -gt 0 ]; then kill $fp 2>/dev/null; echo "serve.sh run: stop requested while waiting for the device lock"; exit 0; fi
  if [ $rc -ne 0 ]; then echo "serve.sh run: device lock not obtained within $LOCK_WAIT s"; exit 1; fi
  echo "serve.sh run: device lock held after $(echo "$(date +%s.%N) - $t0" | bc) s"
  if [ "${TT_SERVE_PRECHECK:-1}" != 0 ]; then
    hc=$(card_health); echo "serve.sh run: card health: ${hc:-no answer}"
    case "$hc" in *"HEALTH OK"*) ;; *)
      echo "serve.sh run: card not healthy: resetting ($SMI -r 0)"; echo "serve.sh run: reset: $(card_reset)"
      hc=$(card_health); echo "serve.sh run: card health after the reset: ${hc:-no answer}"
      case "$hc" in *"HEALTH OK"*) ;; *) echo "serve.sh run: card still unhealthy after a reset; not starting"; exit 75;; esac;;
    esac
  fi
  [ $sigs -gt 0 ] && { echo "serve.sh run: stop requested before the server started"; exit 0; }
  q=""; [ $# -gt 0 ] && q=$(printf '%q ' "$@")
  # docker exec does not forward signals; a non-interactive shell starts background jobs with SIGINT ignored, so a
  # Ctrl-C reaches only this script, which stops the server inside the container.
  docker exec -e HF_HUB_OFFLINE=1 -e ASR_API_KEY -e TT_SERVE_RUN_PID=$$ "$C" bash -c \
    "cd /tt && echo \$\$ > /tmp/$TAG && exec python3 $WORK/serve.py $q" < /dev/null &
  cp=$!
  stopping=""
  while :; do
    n=$sigs; wait $cp; rc=$?
    [ $sigs -eq $n ] && break                  # the client ended: rc is the server's exit status
    [ -n "$stopping" ] && continue             # wait returned because of a signal: wait again
    stopping=1
    p=""; for k in $(seq 1 60); do p=$(srv_pid); [ -n "$p" ] && break; kill -0 $cp 2>/dev/null || break; sleep 0.5; done
    if [ -n "$p" ]; then
      echo "serve.sh run: stopping the server (pid $p in $C)"; docker exec "$C" kill -TERM "$p"
      ( for k in $(seq 1 $((STOP_WAIT * 2))); do sleep 0.5; [ -z "$(srv_pid)" ] && exit 0; done
        echo "serve.sh run: server $p still running after $STOP_WAIT s: SIGKILL (device NOT closed cleanly)"
        docker exec "$C" kill -KILL "$p" ) &
      kp=$!
    fi
  done
  [ -n "${kp:-}" ] && { kill $kp 2>/dev/null; wait $kp 2>/dev/null; }
  echo "serve.sh run: server exited with status $rc"
  docker exec "$C" bash -c ': > /tmp/tt_asr_serve.pid' 2>/dev/null
  end_helpers
  exit $rc;;
wait-ready)
  trap 'echo "serve.sh wait-ready: stop requested"; exit 0' TERM INT
  own=${MAINPID:-}        # systemd sets it for ExecStartPost: the `run` this check belongs to
  t0=$(date +%s.%N); seen=""; gone=0
  while :; do
    p=$(srv_pid)
    if [ -n "$own" ]; then
      kill -0 "$own" 2>/dev/null || { echo "serve.sh wait-ready: the run process $own has ended"; exit 1; }
      # a server started by something else (serve.sh start, another run) does not count as ours
      [ -n "$p" ] && ! docker exec "$C" grep -qxz "TT_SERVE_RUN_PID=$own" /proc/$p/environ 2>/dev/null && p=""
    fi
    if [ -n "$p" ] || [ -z "$own" ]; then
      r=$(health)
      case "$r" in
        *'"status": "ok"'*) echo "serve.sh wait-ready: ready after $(echo "$(date +%s.%N) - $t0" | bc) s (run pid ${own:-?}); $r"; exit 0;;
        *'"status": "failed"'*) echo "serve.sh wait-ready: start-up failed: $r"; exit 1;;
      esac
    fi
    if [ -n "$p" ]; then gone=0; [ -z "$seen" ] && seen=$(date +%s.%N)
    elif [ -z "$own" ] && [ -z "$(holder_pids)" ]; then gone=$((gone + 1))
      [ $gone -ge 3 ] && { echo "serve.sh wait-ready: no server and no run / start process left"; exit 1; }
    fi
    if [ -n "$seen" ] && [ "$(echo "$(date +%s.%N) - $seen > $START_WAIT" | bc)" = 1 ]; then
      echo "serve.sh wait-ready: not ready $START_WAIT s after the server process appeared"; exit 1
    fi
    sleep 1
  done;;
*)
  sed -n '2,32p' "$0"; exit 2;;
esac
