#!/bin/bash
# Build tt-metal / ttnn from src/ (commit 81a4413) into build/, then refresh py/ (a private copy of the installed
# ttnn package with the built libraries swapped in). Run on the HOST: bash tt-metal-dev/build.sh [configure|build|libs|py|all]
#   configure : cmake configure (also fetches the CPM dependencies into cpm/)
#   build     : ninja (everything: libraries, tools, examples, precompile-fw), nice 19, at most JOBS (default 12) jobs
#   libs      : ninja ttnn/_ttnn.so only (libtt_metal.so, _ttnncpp.so, _ttnn.so and their deps): the fast incremental path
#   py        : (re)create $PY (default py/) from the installed wheel and copy the built libraries into it. The package
#               sits in $PY/site-packages/ because ttnn/__init__.py treats a ttnn outside a "site-packages" path as an
#               editable source checkout (runtime root two levels up); there it takes its own directory as the root,
#               exactly as the wheel does.
#               PY=py_<name> publishes to another directory, so the unmodified baseline in py/ stays as it is;
#               select it with TTB_PY=/bench/tt-metal-dev/py_<name> for env_build.sh. Never run it while a device job
#               uses that directory.
#   all       : configure (only if build/ has no build.ninja) + build + py      (default)
# Generated (git-ignored) outputs the project's build writes INTO src/: runtime/, tt_metal/pre-compiled/,
# tt_metal/llrt/hal/generated/, .cpmcache/.
# Never touches /opt/venv or /tt. Everything runs in the container ttw as uid 1000 (files stay user-owned).
# Options mirror setup.py's CIBUILDWHEEL branch (the wheel's build); compiler (clang 20 vs 22.1.8), linker (lld vs mold)
# and libstdc++ headers (GCC 12 vs 15) differ from the wheel's manylinux_2_34 build.
set -euo pipefail
D=/bench/tt-metal-dev
HERE=$(cd "$(dirname "$0")" && pwd)      # this directory on the host (= $D in the container)
C=${TT_CONTAINER:-ttw}
JOBS=${JOBS:-12}
PY=${PY:-py}
case $PY in py|py_*) ;; *) echo "PY must be py or py_<name>"; exit 2;; esac
what=${1:-all}
# (time-out inside the container: a build whose caller is stopped must not live on there; BUILD_TIMEOUT seconds, default 5400)
run() { docker exec -u 1000:1000 -e HOME=$D/tools/home -e JOBS=$JOBS $C timeout -k 10 ${BUILD_TIMEOUT:-5400} bash -c "$1"; }
mkdir -p "$HERE/tools/home"

configure() {
  run "set -e; cd $D/src
    git submodule update --init --depth 1 tt_metal/third_party/tracy tt_metal/third_party/tt-cluster-descriptors
    nice -n 19 cmake -S . -B $D/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$D/build/install \
      -DBUILD_SHARED_LIBS=ON -DTT_INSTALL=ON -DTT_UNITY_BUILDS=ON -DTT_ENABLE_LIGHT_METAL_TRACE=ON \
      -DWITH_PYTHON_BINDINGS=ON -DTT_USE_SYSTEM_SFPI=ON -DENABLE_CCACHE=FALSE -DTT_MATMUL_MODEL_FETCH=OFF \
      -DENABLE_TRACY=OFF -DTT_ENABLE_LTO=OFF \
      -DCMAKE_TOOLCHAIN_FILE=cmake/x86_64-linux-clang-20-libstdcpp-toolchain.cmake \
      -DCPM_SOURCE_CACHE=$D/cpm"
}
build() {
  run "set -e; cd $D/build; nice -n 19 cmake --build . -- -j \$JOBS"
}
libs() {
  run "set -e; cd $D/build; nice -n 19 ninja -j \$JOBS ttnn/_ttnn.so"
}
py() {
  # Fresh copy of the installed package, then the built libraries over it. Only py/ is written.
  # python runs as root in the container and leaves root-owned __pycache__ dirs in py/: remove py/ as root
  docker exec $C bash -c "rm -rf $D/$PY"
  run "set -e; SP=/opt/venv/lib/python3.10/site-packages; P=$D/$PY/site-packages; B=$D/build
    mkdir -p \$P
    cp -a \$SP/ttnn \$SP/ttnn.libs \$P/
    rm -rf \$P/ttnn/__pycache__
    cp -L \$B/ttnn/_ttnn.so \$P/ttnn/_ttnn.cpython-310-x86_64-linux-gnu.so 2>/dev/null || cp -L \$(find \$B -name '_ttnn*.so' -path '*ttnn*' | grep -v _ttnncpp | head -1) \$P/ttnn/_ttnn.cpython-310-x86_64-linux-gnu.so
    for f in _ttnncpp.so libtt_metal.so libtt_stl.so; do cp -L \$(find \$B -name \$f -not -path '*/install/*' | head -1) \$P/ttnn/build/lib/\$f; done
    u=\$(find \$B -name 'libtt-umd.so.*.*.*' -not -path '*/install/*' | head -1); for f in libtt-umd.so libtt-umd.so.0 libtt-umd.so.0.9.17; do cp -L \$u \$P/ttnn/build/lib/\$f; done
    t=\$(find \$B -name 'libtracy.so.*.*.*' -not -path '*/install/*' | head -1); for f in libtracy.so libtracy.so.0.14.1; do cp -L \$t \$P/ttnn/build/lib/\$f; done
    # Do what auditwheel did to the wheel's copies: DT_RPATH relative to the package (no build-tree paths, so a
    # rebuild never changes what py/ loads until this step runs again) and the bundled MPI / hwloc / numa of ttnn.libs.
    PE=$D/tools/pylib/bin/patchelf
    rn() { \$PE --replace-needed libmpi.so.40 libmpi-42210847.so.40.40.7 --replace-needed libhwloc.so.15 libhwloc-61de41b6.so.15.4.1 --replace-needed libnuma.so.1 libnuma-9d148503.so.1.0.0 \$1; }
    \$PE --force-rpath --set-rpath '\$ORIGIN/build/lib:\$ORIGIN:\$ORIGIN/../ttnn.libs' \$P/ttnn/_ttnn.cpython-310-x86_64-linux-gnu.so; rn \$P/ttnn/_ttnn.cpython-310-x86_64-linux-gnu.so
    \$PE --force-rpath --set-rpath '\$ORIGIN/build/lib:\$ORIGIN:\$ORIGIN/../../../ttnn.libs' \$P/ttnn/build/lib/_ttnncpp.so; rn \$P/ttnn/build/lib/_ttnncpp.so
    \$PE --force-rpath --set-rpath '\$ORIGIN:\$ORIGIN/../../../ttnn.libs' \$P/ttnn/build/lib/libtt_metal.so; rn \$P/ttnn/build/lib/libtt_metal.so
    for f in libtt-umd.so libtt-umd.so.0 libtt-umd.so.0.9.17; do \$PE --force-rpath --set-rpath '\$ORIGIN/../../../ttnn.libs' \$P/ttnn/build/lib/\$f; rn \$P/ttnn/build/lib/\$f; done
    for f in libtt_stl.so libtracy.so libtracy.so.0.14.1; do \$PE --remove-rpath \$P/ttnn/build/lib/\$f; done
    ls -la \$P/ttnn/_ttnn*.so \$P/ttnn/build/lib/"
}
case $what in
  configure) configure;;
  build) build;;
  libs) libs;;
  py) py;;
  all) [ -f "$HERE/build/build.ninja" ] || configure; build; py;;
  *) echo "usage: $0 [configure|build|libs|py|all]"; exit 2;;
esac
