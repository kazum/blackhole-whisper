#!/bin/bash
# cjob.sh <seconds> "<command in the container, cwd /tt>"      host-only jobs (NO device) in the container (TT_CONTAINER, default ttw)
# The time-out runs INSIDE the container (timeout -k: TERM, then KILL 10 s later), so the job ends even when the
# calling shell or program is stopped. A bare `docker exec ttw python3 ...` does not: stopping the client
# leaves the process running in the container (2026-12-13: a one-line check that never ended grew to 190 GB over
# 2 h 17 min and the host's OOM killer had to end it). Device jobs go through dev_batch.sh, not this.
# stdin is passed on (use it for here-documents): cjob.sh 60 "python3 -" <<'EOF' ... EOF
T=$1; shift
exec docker exec -i -e HF_HUB_OFFLINE=1 "${TT_CONTAINER:-ttw}" timeout -k 10 "$T" bash -c "cd /tt && $*"
