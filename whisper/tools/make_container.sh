#!/bin/bash
# make_container.sh [tt-metal checkout]     create and start the container every script here assumes (docs/SETUP.md)
#   /work = <repository>/whisper, /bench = <repository>, /tt = the tt-metal checkout (commit 81a4413; default
#   <repository>/whisper/tt-metal-sparse), /root/.cache/huggingface = the host's Hugging Face cache.
# Environment: TT_CONTAINER (default ttw), TT_IMAGE, TT_MEM (default 96g), HF_HOME, TT_BOARD_NAME_FILE (a file
# mounted read-only over the DMI board name: only for boards on which tt-metal reports "Bus ID ... not found").
# Installs the Python packages of tools/requirements.txt / requirements-torch.txt into the container's /opt/venv and
# creates the audio-prep helper's own environment /opt/asr-prep (tools/make_prep_env.sh, requirements-prep.txt; the
# server's long path and formats libsndfile cannot read need it). TT_SKIP_PIP=1: neither.
# The container only sleeps; jobs are started in it with dev_batch.sh (device) and cjob.sh (host only).
# --memory-swap = --memory: a job that runs away is killed at the limit instead of filling the host's swap first.
# --init: PID 1 is docker's init, which reaps processes whose parent has gone (a helper's decoder processes, a job
# cut off by its time-out); without it every such process stays in the container as a zombie until it is restarted.
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
NAME=${TT_CONTAINER:-ttw}
IMAGE=${TT_IMAGE:-ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64@sha256:a74c7182ad1bbe665fbc4a8e0327cab10c300a72a8a16880ae57797c7d86f7a1}
TT=${1:-$ROOT/whisper/tt-metal-sparse}
HF=${HF_HOME:-$HOME/.cache/huggingface}
[ -d "$TT/models/demos/audio/whisper" ] || { echo "no tt-metal checkout at $TT (docs/SETUP.md, section 2)"; exit 1; }
[ -e /dev/tenstorrent ] || { echo "/dev/tenstorrent not found: install the driver first (docs/SETUP.md, section 1)"; exit 1; }
if docker inspect "$NAME" > /dev/null 2>&1; then echo "a container named $NAME exists already"; exit 1; fi
mkdir -p "$HF" "$ROOT/whisper/out"     # whisper/out made on the host: jobs in the container run as root, the server log is written by the host
BOARD=()
[ -n "$TT_BOARD_NAME_FILE" ] && BOARD=(-v "$TT_BOARD_NAME_FILE":/sys/devices/virtual/dmi/id/board_name:ro)
docker run -d --init --name "$NAME" --privileged --network host --memory "${TT_MEM:-96g}" --memory-swap "${TT_MEM:-96g}" \
  --device /dev/tenstorrent:/dev/tenstorrent -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v "$ROOT":/bench -v "$ROOT/whisper":/work -v "$TT":/tt -v "$HF":/root/.cache/huggingface "${BOARD[@]}" \
  -e PYTHONPATH=/tt --entrypoint /bin/bash "$IMAGE" -c "sleep infinity" || exit 1
# the image has ttnn but neither torch nor transformers: add the pinned packages to its environment (network: PyPI and
# download.pytorch.org; a few minutes). TT_SKIP_PIP=1 skips this.
if [ -z "$TT_SKIP_PIP" ]; then
  docker exec "$NAME" bash -c "uv pip install -q --python /opt/venv/bin/python --index-url https://download.pytorch.org/whl/cpu -r /work/tools/requirements-torch.txt \
    && uv pip install -q --python /opt/venv/bin/python -r /work/tools/requirements.txt" || { echo "installing the Python packages failed (container $NAME is left running)"; exit 1; }
  docker exec "$NAME" bash /work/tools/make_prep_env.sh || { echo "creating the prep environment /opt/asr-prep failed (container $NAME is left running)"; exit 1; }
fi
echo "container $NAME is running; check the card: docker exec $NAME bash -c \"cd /tt && python3 /work/tt_health.py\""
