# Optional: tt-metal with two trace patches

Nothing here is needed for the default configuration. The numbers the documents mark "modified tt-metal" were
measured with a tt-metal built from source at commit `81a44138081ce3bc54697e48250bc1b721397bd9` plus patches 0002
and 0003.

| file | |
|---|---|
| `patches/0002-trace-preload-first-config.patch` (+ `.txt`) | when the same trace is replayed back to back, the first program's kernel configuration is written before the replay barrier (`TT_METAL_TRACE_PRELOAD_FIRST`, off by default) |
| `patches/0003-trace-ring-placement.patch` (+ `.txt`) | on top of 0002: placement of kernel configurations in the ring so that the preload is possible (`TT_METAL_TRACE_RING_PLACEMENT`) |
| `patches/0000-...`, `patches/0001-...` | measurement only (a delay to prove a race window; dispatcher time stamps). Not meant for upstream |
| `build.sh` | builds tt-metal from `src/` in the container and makes a private copy of the installed `ttnn` package with the built libraries (`py/`); never touches the image's own environment |
| `env_build.sh` | runs one command with that build: `bash /bench/tt-metal-dev/env_build.sh python3 /work/sram_whisper.py ...` |

```bash
git clone https://github.com/tenstorrent/tt-metal.git tt-metal-dev/src      # full clone, with submodules as tt-metal documents
cd tt-metal-dev/src && git checkout 81a44138081ce3bc54697e48250bc1b721397bd9
git apply ../patches/0002-trace-preload-first-config.patch ../patches/0003-trace-ring-placement.patch
cd ../.. && bash tt-metal-dev/build.sh
```

Each patch's `.txt` has its motivation, measurements, how it was tested and what it does not cover. The patches
are modifications of tt-metal source files (Apache-2.0, Copyright Tenstorrent) and are distributed under the same
licence; new files inside them are Apache-2.0 as well. They have not been submitted to tt-metal.
