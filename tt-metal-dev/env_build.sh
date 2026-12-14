#!/bin/bash
# Select the source build (tt-metal-dev/py = installed ttnn package with the libraries from tt-metal-dev/build) for one
# command, INSIDE the container ttw. Nothing global is changed: a plain python3 still imports /opt/venv's ttnn.
#   bash /bench/tt-metal-dev/env_build.sh python3 /work/sram_whisper.py ...    (runs one command with the build)
#   . /bench/tt-metal-dev/env_build.sh                                          (exports into the current shell)
# TTB_PY selects another published copy (build.sh with PY=py_<name>), default /bench/tt-metal-dev/py.
# TTB_CACHE overrides the JIT cache directory (default: /bench/tt-metal-dev/cache/build, never the default cache).
# Runtime root: ttnn/__init__.py sets it to the package's own directory, i.e. py/site-packages/ttnn (= the wheel's device sources);
# TT_METAL_RUNTIME_ROOT is left unset on purpose, as for the wheel runs.
export PYTHONPATH=${TTB_PY:-/bench/tt-metal-dev/py}/site-packages${PYTHONPATH:+:$PYTHONPATH}
export TT_METAL_CACHE=${TTB_CACHE:-/bench/tt-metal-dev/cache/build}
if [ "${BASH_SOURCE[0]}" = "$0" ] && [ $# -gt 0 ]; then exec "$@"; fi
