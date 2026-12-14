#!/bin/bash
# make_prep_env.sh [prefix]     run INSIDE the container: creates the audio-prep helper's Python environment
#   <prefix>/python  uv-managed CPython 3.12.14 (downloaded by uv)
#   <prefix>/venv    virtual environment with tools/requirements-prep.txt (PyAV, onnxruntime, faster-whisper's VAD, onnx)
#   <prefix>/venv/share/silero_split   Silero v6 split by split_model.py (front.onnx, rnn.onnx, split.json; generated
#                    from the installed silero_vad_v6.onnx and self-tested bit-identical, never downloaded)
# Default prefix /opt/asr-prep. It never touches /opt/venv. serve.py starts <prefix>/venv/bin/python prep_helper.py
# (option --prep-python). For an existing container: docker exec ttw bash /work/tools/make_prep_env.sh
# An existing environment without the split model gets the missing packages (onnx) and the split; nothing else changes.
# Network: PyPI and uv's Python downloads.
set -e
P=${1:-/opt/asr-prep}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ ! -x "$P/venv/bin/python" ]; then
  mkdir -p "$P"
  export UV_PYTHON_INSTALL_DIR="$P/python" UV_PYTHON_BIN_DIR="$P/bin"
  uv python install 3.12.14
  uv venv --python 3.12.14 --managed-python "$P/venv"
  uv pip install -q --python "$P/venv/bin/python" -r "$HERE/requirements-prep.txt"
elif [ -f "$P/venv/share/silero_split/split.json" ]; then
  echo "$P/venv exists already with the split Silero model; nothing done"
else
  uv pip install -q --python "$P/venv/bin/python" -r "$HERE/requirements-prep.txt"
fi
if [ ! -f "$P/venv/share/silero_split/split.json" ]; then
  "$P/venv/bin/python" -I "$HERE/../split_model.py" "$P/venv/share/silero_split"
fi
"$P/venv/bin/python" -I -c "import av, onnxruntime, numpy, onnx, faster_whisper.vad; print('prep env ok: av', av.__version__, 'onnxruntime', onnxruntime.__version__, 'numpy', numpy.__version__, 'onnx', onnx.__version__)"
