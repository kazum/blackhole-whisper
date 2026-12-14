#!/bin/bash
# Run Whisper on the Blackhole card and print per-clip latency.
#   ./run_tt_whisper.sh <hf_repo> <language> <repeats>
#   e.g. ./run_tt_whisper.sh openai/whisper-large-v3-turbo ja 10
# Uses the slim tt-metalium image plus tt-metal-sparse/, a sparse tt-metal checkout at the
# commit matching the image's ttnn wheel (81a4413). The board_name mount is the workaround
# for the "Bus ID 133 not found" bug on this motherboard.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
IMG=ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64:latest-rc
C=${TT_STOCK_CONTAINER:-ttw-stock}     # its own container (removed before and after the run), not the one of tools/make_container.sh
mkdir -p "$HOME/.cache/huggingface"
docker rm -f "$C" >/dev/null 2>&1 || true
docker run -d --name "$C" --privileged --log-driver none \
  -v /dev/hugepages-1G:/dev/hugepages-1G --device=/dev/tenstorrent:/dev/tenstorrent \
  -v "$HOME/.config/tenstorrent/board_name:/sys/devices/virtual/dmi/id/board_name:ro" \
  -v "$W/tt-metal-sparse:/tt" -v "$W:/work" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -e PYTHONPATH=/tt --network=host --entrypoint /bin/bash "$IMG" -c "sleep infinity" >/dev/null
docker exec "$C" bash -c "uv pip install -q --python /opt/venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
  uv pip install -q --python /opt/venv/bin/python transformers datasets evaluate jiwer scipy loguru tqdm pytest soundfile librosa opencv-python-headless pillow"
docker exec "$C" bash -c "cd /tt && python3 /work/tt_whisper.py $1 $2 $3 2>&1 | grep -E '^MODEL|^RESULT|Traceback|Error|FATAL'"
docker rm -f "$C" >/dev/null
