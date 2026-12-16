# Setup

Everything was developed and measured on one machine. Other configurations may work but were not tried.

## What was used

| | |
|---|---|
| accelerator | Tenstorrent Blackhole p150b, one card, AICLK 1350 MHz |
| firmware / driver | firmware bundle 19.17.1, `tt-kmd` 2.13.0 (DKMS), installed with `tt-installer` 3.6.4 |
| host | AMD EPYC 9124 (16 cores), 188 GB RAM, Ubuntu 22.04, kernel 5.15, 1-GB huge pages as set up by `tt-installer` |
| container image | `ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64@sha256:a74c7182ad1bbe665fbc4a8e0327cab10c300a72a8a16880ae57797c7d86f7a1` (pulled as `:latest-rc` on 2026-12-11) |
| ttnn in the image | `0.1.dev1+g81a4413`, i.e. tt-metal commit `81a44138081ce3bc54697e48250bc1b721397bd9` |
| Python packages added to the image's environment | torch 2.14.1 (CPU), transformers 5.20.2, soundfile, soxr, librosa, aiohttp, jiwer, pyarrow, datasets and their dependencies: 79 pinned packages in `whisper/tools/requirements*.txt` (Python 3.10, numpy 1.26.4 and ttnn come with the image) |
| audio-prep environment (server's long path) | `/opt/asr-prep` in the container: CPython 3.12.14 installed by `uv`, with faster-whisper 1.2.1 (its Silero VAD v6 model and VAD functions), PyAV 19.0.2, onnxruntime 1.31.0, numpy 2.5.4, onnx 1.23.2 and their dependencies: 25 pinned packages in `whisper/tools/requirements-prep.txt` |
| host tools | `tt-smi` (from `tt-installer`), used by the job wrapper to reset the card after a hang; `docker`, and the usual command-line tools the scripts call on the host: `flock`, `timeout`, `awk`, `sed`, `date`, `bc`, `curl`, `pgrep`, `setsid`, `nohup` (`serve.sh`), `systemctl` and `loginctl` (the optional systemd unit) |

The kernels use tt-metal internals (LLK calls, the layout of L1, the dispatch of traces) as they are at that
commit. **A different tt-metal commit will very likely not work unchanged.** If the image digest above is no longer
available, build tt-metal at that commit and use its wheel in an equivalent environment.

The repository is mounted into the container; the only things installed there are the pinned package lists above.

## 1. Card and driver

Install driver, firmware, huge pages and `tt-smi` with Tenstorrent's `tt-installer`, and check that `tt-smi` shows
the card. The p150b is passively cooled: with weak chassis airflow, about two minutes of continuous utterances
reached the 90 C throttle limit here, the firmware lowered the clock and everything became about 1.3x slower
(results unchanged). Watch `/sys/class/tenstorrent/tenstorrent!0/tt_aiclk` (1350 when not throttled) and the
`blackhole` hwmon sensors; `thermal_sampler.sh <log>` samples them once a second.

On the board used here (Supermicro H13DSG-O-CPU) tt-metal stopped with `Bus ID 133 not found`. tt-metal
(`tt_metal/fabric/physical_system_discovery.cpp`) reads the board name and keeps a table of known boards with the
bus numbers of their card slots: for a board in the table it accepts only those bus numbers, and this board is in
the table without the bus the card sits on (133 = 0x85); for a board name that is not in the table it prints a
warning ("Unknown motherboard ...") and carries on. What was done here: a one-line file with a name that is not in
the table, mounted read-only over the board name in the container (`TT_BOARD_NAME_FILE`, section 3):

```bash
echo H13DSG-O-CPU-custom > ~/tt_board_name
TT_BOARD_NAME_FILE=~/tt_board_name bash whisper/tools/make_container.sh
```

Most machines will not need it.

## 2. tt-metal checkout (Python side of the Whisper demo)

The pipeline imports a few modules of tt-metal's Whisper demo (`models/demos/audio/whisper/...`) from a checkout
mounted at `/tt`. A partial, sparse checkout at the commit of the wheel is enough:

```bash
git clone --filter=blob:none --no-checkout https://github.com/tenstorrent/tt-metal.git whisper/tt-metal-sparse
cd whisper/tt-metal-sparse
git sparse-checkout set --no-cone /models/demos/audio/whisper/ /models/demos/utils/ /models/common/ /models/perf/ \
    /tt_py_test_utils_common/ /models/sample_data/
git checkout 81a44138081ce3bc54697e48250bc1b721397bd9
cd ../..
```

(`whisper/tt-metal-sparse/` is in `.gitignore`. A full clone at that commit works as well.)

## 3. Container

```bash
bash whisper/tools/make_container.sh            # creates and starts the container "ttw", installs the Python packages
docker exec ttw bash -c "cd /tt && python3 /work/tt_health.py"     # prints HEALTH OK (only while no job or server uses the card)
```

`make_container.sh` runs the image with `--init --privileged --network host`, a memory limit with the same value
for `--memory` and `--memory-swap` (so a runaway job is stopped at the limit instead of filling the host's swap),
the card (`/dev/tenstorrent`), the huge pages, and the mounts below, which every script in the repository assumes.
With `--init`, PID 1 in the container is docker's init, which reaps processes whose parent has gone (for example
the prep helper's decoder processes after a job that was cut off); without it they stay as zombies until the
container is restarted. Then (network access needed; a few
minutes; `TT_SKIP_PIP=1` skips both steps):

1. it installs the packages of `whisper/tools/requirements-torch.txt` (from download.pytorch.org) and
   `requirements.txt` (from PyPI) with `uv` into the image's environment `/opt/venv`;
2. it runs `whisper/tools/make_prep_env.sh`, which creates the audio-prep environment `/opt/asr-prep` for the API
   server's long path and for audio formats libsndfile cannot read: `uv` downloads CPython 3.12.14 into
   `/opt/asr-prep/python`, makes the virtual environment `/opt/asr-prep/venv` with the packages of
   `requirements-prep.txt`, and builds the split Silero VAD model into `/opt/asr-prep/venv/share/silero_split` from
   the model file inside the installed faster-whisper package (`whisper/split_model.py`; it checks that the two parts
   give the full model's output bit for bit and prints `split self-test: 6000 windows bit-identical to the full model`). It ends
   with `prep env ok: av 19.0.2 onnxruntime 1.31.0 numpy 2.5.4 onnx 1.23.2`; `/opt/venv` is not touched. uv's note
   that `/opt/asr-prep/bin` is not on the PATH needs no action (the scripts call that Python by its full path).

`make_container.sh` ends with `container ttw is running; check the card: ...`.

For a container made earlier without it, run `docker exec ttw bash /work/tools/make_prep_env.sh` once (an existing
environment without the split model gets the packages of the list and the split; one that has the split is left as
it is). Neither the pipeline nor `tools/validate.sh` needs it.

The mounts:

| in the container | on the host |
|---|---|
| `/work` | `<repository>/whisper` |
| `/bench` | `<repository>` |
| `/tt` | the tt-metal checkout (default `<repository>/whisper/tt-metal-sparse`, or the first argument) |
| `/root/.cache/huggingface` | `$HF_HOME` or `~/.cache/huggingface` |

Environment variables it understands: `TT_CONTAINER` (name, default `ttw`), `TT_IMAGE`, `TT_MEM` (memory limit,
default `96g`, used for `--memory` and `--memory-swap`: a runaway host process in the container once grew to
190 GB), `TT_BOARD_NAME_FILE` (the workaround of section 1). The container only sleeps (`sleep infinity` under the
init process); all jobs are started in it with the two wrappers below. Commands are run
with the working directory `/tt`. The commands in these documents name the container `ttw`, the default; if you set
`TT_CONTAINER`, use that name in them instead (the wrappers and `serve.sh` read `TT_CONTAINER` themselves).

Jobs in the container run as root: what they write on the host (the model cache, `whisper/fleurs_*`, the files under
`whisper/out/`, Python's `whisper/__pycache__/`) belongs to root. Give the container a cache directory of its own (`HF_HOME=<directory>` when you run
`make_container.sh`) if you also use the Hugging Face cache outside it.

## 4. Job wrappers

Use these for everything; they are what kept the card and the host healthy during development.

- `whisper/tools/dev_batch.sh <seconds> "<command>"` - a device job. Takes the device lock (`.device.lock` in the
  repository root, `TT_DEVICE_LOCK` to change; every checkout and the server that use the same card must name the
  same lock file, or they do not exclude each other), checks the card before and after with `tt_health.py`, resets
  it with `tt-smi -r 0` when it is not healthy (and does not run the job if it is still unhealthy), and runs the
  command with a time-out inside the container. It exits with the job's exit status (124 or 137 after a time-out),
  and non-zero when the card was unhealthy after the job; the last line is `GUARD OK` or `GUARD FAILED (...)`. The
  command must not contain quotes or pipes: put anything complex into a script. Before the job it reports processes
  in the container that are older than 3 hours (except PID 1 and the container's own `sleep infinity`); with
  `TT_KILL_STALE=1` it kills them, which is meant only for a container that runs nothing but these jobs.
- `whisper/tools/cjob.sh <seconds> "<command>"` - a host-only job in the container (evaluation, comparisons), with
  the time-out inside the container. A plain `docker exec` keeps running when its client is stopped.
- `ttrun "<command>"` (repository root) takes the same device lock and runs the command in the container, without
  the health checks and without a time-out; `tools/val6_env.sh` uses it. Prefer `dev_batch.sh`.

Both set `HF_HUB_OFFLINE=1`: download the model and the data once with plain `docker exec` (README, quick start).

`sram_whisper.py` imports tt-metal's Whisper demo module (`models/demos/audio/whisper/demo/demo.py`), which asks
ttnn for the device ids when it is imported. So `sram_whisper.py`, and the test and probe scripts that import it or
that module at their top, open the driver as soon as they start, even for `--help`, and wait while another process
holds the card: run them as device jobs.

## 5. Data

### Reference files (submodule `whisper/refdata`)

The reference token ids and the vocabulary files made from datasets are not in this repository: they come from the
data repository `blackhole-whisper-data`, included as the git submodule `whisper/refdata` ([DATA.md](DATA.md)). The
pipeline and the tools read them in `whisper/vocab/` and `whisper/cer_debug/`, so copy them there; git ignores the
copies.

```bash
git submodule update --init      # not needed in a clone made with --recurse-submodules
cp -r whisper/refdata/vocab whisper/refdata/cer_debug whisper/
(cd whisper && sha256sum -c refdata/SHA256SUMS)
```

The check must print `OK` for all thirteen files. Copy them again whenever the submodule changes (after
`git submodule update`).

### Audio

No audio is shipped. `whisper/fetch_fleurs.py` downloads a FLEURS split from the Hugging Face hub and unpacks it to
`wav` files plus `meta.json` (file names `f0000.wav` ... in the order of the split, which is what the reference id
files are keyed by). It reads the split's shard list first, downloads every shard from one commit of the dataset's
parquet branch (printed as `REVISION ...`; the branch is not pinned) and stops with an error unless the number of
clips equals the line count of the reference id file of the same set (647 English and 650 Japanese test clips;
validation / train: 394 / 2,602 English, 266 / 2,292 Japanese). `meta.json` is written last, so a directory without
it is incomplete, and a directory that already holds one is refused: give each run a new directory. If the script
stops with `no reference id file ...`, the reference files of the step above are not in place: place them rather
than pass `--expect`.

```bash
for s in "test /work/fleurs_en" "validation /work/fleurs_en_dev" "train /work/fleurs_en_train"; do set -- $s
  docker exec ttw bash -c "cd /tt && python3 /work/fetch_fleurs.py en_us $2 $1"; done
# Japanese: ja_jp, /work/fleurs_ja, /work/fleurs_ja_dev, /work/fleurs_ja_train
```

The test splits of both languages are enough for the quick start and for `tools/validate.sh`; the six-set runs need
all three of each. The other corpora and their preparation scripts are listed in [DATA.md](DATA.md). Jobs run with
`HF_HUB_OFFLINE=1`, so the model must be downloaded once beforehand (README, quick start). Before section 6, check:

```bash
docker exec ttw bash -c "ls /work/fleurs_en/meta.json /work/fleurs_ja/meta.json && cd /tt && HF_HUB_OFFLINE=1 python3 -c \
  \"from transformers import WhisperForConditionalGeneration as W; W.from_pretrained('openai/whisper-large-v3-turbo'); print('model ok')\""
```

## 6. First run

The first run of a program compiles its kernels (a few minutes in total for the pipeline; cached under
`/tt/generated` and in the container's home afterwards). The first two utterances of each language in a process
capture the traces and are excluded from every timing in this repository.

```bash
bash whisper/tools/validate.sh            # stress runs and both FLEURS test sets against the reference ids
```

It exits 0 only if every stage passed (last line `VALIDATE PASS ...`) and writes each run into a new directory
`whisper/out/validate/<date>-<time>-<pid>/`.

If a job is killed while a kernel hangs, later jobs can hang in their first program until the card is reset
(`tt-smi -r 0`, no root needed); `dev_batch.sh` does that by itself.

## 7. Optional: modified tt-metal

`tt-metal-dev/patches/` holds two patches to tt-metal's trace code (`0002`: a trace's first kernel configuration is
written before the replay barrier; `0003`: where the trace allocator places configurations in the ring) that
remove a launch wait of about 3 us per token, and two measurement-only patches (`0000`, `0001`). They need a
tt-metal build from source at the commit above ([../tt-metal-dev/README.md](../tt-metal-dev/README.md)); numbers
measured with them are marked as such everywhere. The default configuration does not need them.
