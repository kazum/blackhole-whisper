#!/bin/bash
# Test helper (host side): run a device command that may hang while holding the device lock; on a timeout reset
# the card before the lock is released.   hang_guard.sh <seconds> "<command in the container, cwd /tt>"
# Environment: TT_CONTAINER (default ttw), TT_DEVICE_LOCK (default <repo>/.device.lock), TT_SMI (see dev_batch.sh).
T=$1; shift
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
export TT_CONTAINER=${TT_CONTAINER:-ttw}
SMI0=$HOME/.tenstorrent-venv/bin/tt-smi; [ -x "$SMI0" ] || SMI0=tt-smi; export TT_SMI=${TT_SMI:-$SMI0}
flock "${TT_DEVICE_LOCK:-$ROOT/.device.lock}" bash -c '
docker exec -e HF_HUB_OFFLINE=1 "$TT_CONTAINER" bash -c "cd /tt && timeout '"$T"' $*"
rc=$?
echo "GUARD exit $rc"
if [ $rc = 124 ] || [ $rc = 137 ]; then
  echo "GUARD timeout: resetting the card"
  timeout 300 "$TT_SMI" -r 0 2>&1 | tail -1
  docker exec -e HF_HUB_OFFLINE=1 "$TT_CONTAINER" bash -c "cd /tt && timeout 120 python3 /work/tt_health.py 2>&1 | grep -E \"HEALTH|Error|FATAL\""
fi
' _ "$@"
