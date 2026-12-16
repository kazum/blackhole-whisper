# Whisper large-v3-turbo on Tenstorrent Blackhole: SRAM-resident 8-bit decoder, custom kernels

Speech recognition on one Tenstorrent Blackhole p150b card, built on
[tt-metal](https://github.com/tenstorrent/tt-metal): single utterances (up to 30 s) in about 16 ms, and long
recordings through an OpenAI-compatible server at several hundred times real time. The decoder's weights live in
the cores' SRAM as 8-bit values, every decoder layer is one custom program, and the greedy loop replays a trace of
two token steps whose tokens are fed back on the card - also in Whisper's timestamp mode, whose rules run on the card. The encoder runs as
custom programs too. English and Japanese are supported, switchable per request (see "Languages" below).

## Results at a glance

FLEURS test sets, one utterance at a time, quiet host. The timings were measured on the validated state `v29`
(2026-12-14, two rounds). The state of this repository is `v31` (2026-12-15): `v30` and `v31` changed host code and
added the timestamp rules to one kernel under a define that the default path does not set; they gave the reference
token ids and the same per-token device times in their validation runs, but the quiet-host timing was not repeated
on them:

| | English (647 clips) | Japanese (650 clips) |
|---|---|---|
| wall time per utterance, median (in-process, features to text) | 15.2 ms | 16.2 - 16.3 ms |
| host features (log-mel), all runs | 1.16 - 1.28 ms | 1.16 - 1.28 ms |
| features to first token (encoder, cross-attention K/V, reload, prompt) | 8.75 ms | 8.72 ms |
| decoder loop time / recorded tokens (the first token comes from the prompt) | 196.3 us | 136.3 us |
| error rate | WER 6.11 % | CER 4.86 % |

For orientation (same audio):

| system | English | Japanese |
|---|---|---|
| tt-metal's Whisper demo (commit `81a4413`, its model allow-list bypassed to load large-v3-turbo), same card | - | CER 5.29 %, 178 ms median |
| PyTorch float32 model on a CPU, greedy (648 clips) | - | CER 4.68 % |
| faster-whisper fp16 on a V100, beam 1, VAD off (server time over HTTP) | WER 6.25 %, 141 ms median | CER 4.83 %, 169 ms median |

What these numbers are and are not:

- **Measurement boundary**: the audio is already in memory as 16 kHz float32; the time covers log-mel features on
  the host, the card, and the text. File reading, HTTP and the first utterances after start-up (compilation, trace
  capture) are outside. The V100 numbers are server-side times of an HTTP service, a different boundary.
- **Decoding**: greedy, no timestamps, one 30-s window, with a repetition fallback and a guard for stock-phrase
  outputs. Not beam search. Long recordings take a different path (timestamp mode, voice-activity detection on the
  host); its numbers are under "Long audio" below.
- **Numerics**: decoder and vocabulary weights are 8-bit block floats, the encoder uses 8-bit weights in most
  matrices; the vocabulary table is restricted per language (`whisper/vocab/keep_en_script.json`,
  `keep_ja_100.json`). Accuracy was tracked on six FLEURS sets (6,851 clips) and on six other public corpora.
- **Not a limit claim.** With this approach the time that could be recovered easily without losing accuracy has
  largely been recovered, but it is not shown that this is the limit of the hardware; the lower bound of the encoder is
  the least understood part. Open items are listed under "Limits and open items" below.
- The `wall_ms` values inside the reference id files (`whisper/cer_debug/g28_*.jsonl`) are those of the runs that
  produced the files, not the timings of the table above.
- Results that need a modified tt-metal (`tt-metal-dev/patches/`) are always reported separately; everything above
  is with the stock wheel.

## Long audio

Through the API server (`mode=auto` for anything over 30 s; [docs/SERVER.md](docs/SERVER.md)), loopback, one card,
client time including the upload, recovery on:

| | |
|---|---|
| a 15.8-minute English test file built from FLEURS clips (below) | 1.14 s as float32 WAV, 1.18 s as Ogg Opus 32 kbit/s; card busy 1.0 s for 56 windows |
| a 74-minute Japanese test file (not distributed: a 60-minute recording followed by the first 14 minutes of the FLEURS-built Japanese test file), Ogg Opus 32 kbit/s mono, 16 MB | 5.55 s (about 800x real time), the same whether sent unpaced, at 117 MB/s or at 11.7 MB/s; 5.41 s as 16 kHz WAV |
| where the time goes (74-minute Opus file) | first window on the card after 0.12 - 0.13 s; VAD done after 1.72 - 1.84 s; the device worker was busy about 5.2 - 5.3 s (about 20 ms per 30-s window: encoder, timestamp pass, and the host's features and window preparation between windows) and waited for the helper 0.14 - 0.16 s |
| a 60-minute Japanese recording (not distributed), 16 kHz WAV, 115 MB | 4.52 s unpaced, 4.55 s at 117 MB/s (about 1 GbE), 10.05 s at 11.7 MB/s (about 100 Mbit/s): processing runs while the upload arrives |
| short requests during back-to-back 74-minute jobs | median 38 - 40 / 40 - 42 ms (en / ja), p95 51 / 52 - 54 ms (measured before the last two changes of the server; not repeated since) |
| timestamp-mode decoding on the card, per token | 209.2 us (en) / 142.7 us (ja), against 202.1 / 139.5 us for the default loop (both: slope of a fit of pass time over tokens, all test clips; host-driven: 1345 / 621 us) |

Input: anything FFmpeg reads (WAV, FLAC, MP3, M4A / AAC, OGG, WebM, ...), up to 4 hours by default; PCM WAV and Ogg
Opus are processed while they arrive, mono Ogg Opus is decoded in parallel pieces whose boundaries are checked against
each other and against the start of a sequential decode, with a checked fallback to sequential decoding (see "Limits
and open items"). Output: `json`, `text`, `verbose_json` (segments with times and token ids, timing breakdown), `srt`,
`vtt`; segments do not overlap in time (`tidy`, on by default).

Accuracy on 15-minute files built by `whisper/mk_longtest.py` from FLEURS test clips (gaps, four silences of
20 - 60 s, random gains of 0 .. -20 dB), error / dropped clips:

| | each clip alone (utterance path) | long path, recovery off | long path, recovery on (default) |
|---|---|---|---|
| English, 70 clips, WER | 4.38 % | 9.08 % / 3 | 4.84 % / 0 |
| Japanese, 53 clips, CER | 4.59 % | 8.03 % / 1 | 5.20 % / 0 |

The same two files as Ogg Opus 32 kbit/s (`whisper/tools/av_encode.py`), recovery on: 5.23 % (English) and 5.01 %
(Japanese), no clip dropped.

Fourteen more such files from FLEURS dev / train and five other public corpora, with the commands that build them,
are in [docs/SERVER.md](docs/SERVER.md#measurements): recovery lowers the error on 13 of the 16 files and raises it
on 3 (by 0.12 - 0.65 points). On the seven files made after its settings were fixed it lowers the error on 5 and
raises it on 2; paired clip bootstrap on those seven: -0.67 points for Japanese (95 % interval -0.99 .. -0.36),
-1.21 for English (-2.93 .. +0.04, an interval that includes zero).

For orientation: faster-whisper (large-v3-turbo, fp16) on one V100 GPU behind an HTTP service took 24 - 26 s for
the 60-minute file in its fastest settings (beam 5 sequential, or beam 1 batched), 49 - 53 s with beam 1
sequential and 87 s with word timestamps (a different engine of that service). These are server-side processing times with different decoder settings,
not the same work.

To try it (after the quick start below, with the server running):

```bash
mkdir -p whisper/out
bash whisper/tools/cjob.sh 300 "python3 /work/mk_longtest.py en /work/fleurs_en /work/out/lt_en15m.wav /work/out/lt_en15m.json"
curl http://127.0.0.1:9000/v1/audio/transcriptions -F language=en -F response_format=srt -F file=@whisper/out/lt_en15m.wav
```

Japanese: `ja` and `/work/fleurs_ja` for `mk_longtest.py`, `-F language=ja` for the request. Send the form fields
before the file, as here: a field that comes after the file and differs from the server's default makes the server
redo the work it started during the upload.

## How it works, in short

- **Weights resident in SRAM.** tt-metal's decoder fetches weights over the on-chip network for every matmul. Here
  each core keeps its slice of every decoder matrix in its own L1 memory: one "arena" tensor allocated on all
  cores, with views placed inside it (`whisper/sram_decoder.py`). 16-bit weights do not fit, 8-bit weights do.
- **The SRAM is handed over per utterance.** The encoder needs the same memory, so the decoder image is released
  and reloaded from a DRAM copy around every encoder run (about 0.1 ms); the same reload switches language.
- **One program per decoder layer** (`whisper/fused.py`, `whisper/kernels/dl_*.cpp`, `da_*.cpp`): 20 cores per
  layer (one per attention head) plus attention cores; vectors travel as dense bytes over the NoC; layer norm,
  attention, both feed-forward matmuls, bias and GELU are stages of one kernel.
- **Two token steps per trace replay** (`whisper/sram_whisper.py`, `TRACE_STEPS=2`): embedding, 4 layers, final
  norm, vocabulary table, argmax, and the token is written back on the card. The host keeps the next replays queued
  and only reads which tokens came out, through a small record in a core's L1 that it polls; there is no host round
  trip per token.
- **Vocabulary table** (`whisper/vocab_prog.py`, `kernels/vp_*.cpp`): English too big for SRAM, the remainder
  streamed from DRAM every token (the English step is DRAM-bandwidth bound); Japanese fully resident.
- **Encoder** (`whisper/enc_*.py`, `kernels/e*.cpp`): our own programs for Q/K/V, attention, add + norm and the
  feed-forward layers, weights streamed from DRAM and broadcast down the columns, front end and cross-attention
  K/V in the same trace.
- **Timestamp mode on the card** (`kernels/vp_io.cpp` under `VP_TSR`, `whisper/ts_rules.py`,
  [docs/TIMESTAMP_RULES.md](docs/TIMESTAMP_RULES.md)): Whisper's timestamp rules (pairs, no going back, the
  first-token limit, "timestamps win when their summed probability exceeds the best text token") are applied by
  the vocabulary program in integer arithmetic, with a small state kept on the card. A step whose decision is too
  close to call is flagged and decided by the host with the reference rule, so the token ids equal the host-driven
  reference; that happened for 3 of the 53,451 tokens of the two FLEURS test sets.
- **Long audio** (`whisper/longform.py`, `whisper/prep_helper.py`, [docs/SERVER.md](docs/SERVER.md)): a helper
  process on the host decodes the upload and runs the voice-activity detection in parallel, ahead of the card; the
  card decodes one 30-s window after the other inside the speech regions, moving on by the last timestamp as
  Whisper's own long-form transcription does.

## Languages

English and Japanese are the two languages built and validated here. English is the primary language and Japanese
an additional one: the server treats a request that names no language as English (`--language`). In this code base
a language consists of:

- a keep list and token counts in `whisper/vocab/` (`keep_en_script.json`, `keep_ja_100.json`, `counts_<lang>.npy`;
  the ones made from datasets are copied there from the submodule `whisper/refdata`),
  built by `whisper/vocab_prune.py` (script classes: a text token is kept when its characters are usable in English or
  Japanese text), `vocab_count.py` (one text corpus per language), `vocab_plan.py` and, for the English list,
  `whisper/wt/ev/keep_rule.py` ([docs/DATA.md](docs/DATA.md));
- its entries in `LANGS`, `KEEP` and `LANG_NAME` in `whisper/serve.py` and in `STOCK_PHRASES` (the stock-phrase guard)
  in `whisper/sram_whisper.py`, and its density threshold for the long path's `sparse` recovery and its text units
  for the duplicate test of the output tidying (`TIDY_MIN`, `tidy_units`) in `whisper/longform.py`;
- reference token ids of its FLEURS sets in `whisper/cer_debug/` (copied from `whisper/refdata`) and its
  normalisation and metric in `whisper/eval_sets.py` (word error rate for English, character error rate for
  Japanese).

Adding a language is not packaged as one command and has been done only for these two. Contributions that add a
language are welcome; they are accepted the way every change is (see "Checking a change"): the existing languages
keep identical token ids, and the new language comes with its keep list, its reference ids and an evaluation (the
files made from datasets go to the data repository).

## Setup and quick start

Hardware, firmware, container and the tt-metal checkout are described in [docs/SETUP.md](docs/SETUP.md). With the
container running (`ttw` in the commands is the default container name; use yours if you set `TT_CONTAINER`):

```bash
# once, on the host (no container needed): the data files of the submodule whisper/refdata, copied to where the
# tools read them (docs/SETUP.md, section 5)
git submodule update --init      # not needed in a clone made with --recurse-submodules
cp -r whisper/refdata/vocab whisper/refdata/cer_debug whisper/
(cd whisper && sha256sum -c refdata/SHA256SUMS)
# once: the model and a test set (network access to huggingface.co). Skip the fetch_fleurs.py line if the sets were
# already fetched (docs/SETUP.md, section 5): a directory that holds a meta.json is refused.
mkdir -p whisper/out
docker exec ttw bash -c "cd /tt && python3 /work/fetch_fleurs.py en_us /work/fleurs_en test"
docker exec ttw python3 -c "from transformers import WhisperForConditionalGeneration, WhisperProcessor as P; \
  WhisperForConditionalGeneration.from_pretrained('openai/whisper-large-v3-turbo'); P.from_pretrained('openai/whisper-large-v3-turbo')"

# transcribe the clips (device job: lock + health check of the card before and after)
bash whisper/tools/dev_batch.sh 1200 "python3 /work/sram_whisper.py en /work/fleurs_en /work/out/en.jsonl --keep /work/vocab/keep_en_script.json"

# token ids against the reference of the validated state, and the error rate
bash whisper/tools/cjob.sh 300 "python3 /work/tools/cmp_ids.py /work/cer_debug/g28_en.jsonl /work/out/en.jsonl"
bash whisper/tools/cjob.sh 600 "python3 /work/eval_sets.py en /work/cer_debug/g28_en.jsonl /work/out/en.jsonl"
```

The first lines place the data files: the reference token ids and the vocabulary files made from datasets come from
the data repository, included as the git submodule `whisper/refdata` ([docs/DATA.md](docs/DATA.md)); the pipeline
and the tools read the copies in `whisper/vocab/` and `whisper/cer_debug/`, which git ignores. The check must print
`OK` for all thirteen files; copy them again after the submodule changes.

`fetch_fleurs.py` stops with an error unless it got the whole set (647 English, 650 Japanese test clips).
`sram_whisper.py` prints an exception as an `ERR` line and exits 0, and it does not touch the output file when it
fails before opening it (device, kernels, warm-up): trust the output only after the run's `DONE 647 clips` line.
`cmp_ids.py` exits non-zero unless the output holds exactly the reference's clips, in its order, with identical ids.

Japanese (650 clips): `ja` (`ja_jp` for `fetch_fleurs.py`), `/work/fleurs_ja`, `--keep /work/vocab/keep_ja_100.json`,
reference `g28_ja.jsonl`. The last line of the run (`DONE ...`) has the medians of every stage. Both languages in one
process, in the construction order that was validated (Japanese first):
`... ja /work/fleurs_ja /work/out/mix.jsonl --keep /work/vocab/keep_ja_100.json --lang2 en --keep2 /work/vocab/keep_en_script.json --clips2 /work/fleurs_en`.
That run ends with `DONE 1297 clips`; compare each language's part with `cmp_ids.py /work/cer_debug/g28_ja.jsonl
/work/out/mix.jsonl --lang ja` and `g28_en.jsonl ... --lang en`.

## API server

`whisper/serve.py` is an OpenAI-compatible endpoint (`POST /v1/audio/transcriptions`, `GET /v1/models`, `GET
/health`) on top of the same pipeline, without `prompt`, language detection, word timestamps or log probabilities;
see [docs/SERVER.md](docs/SERVER.md#api). Audio of up to 30 s takes the
utterance path; anything longer (any container that FFmpeg reads, up to four hours by default) takes the long path
and can be returned as text, JSON with segment times, SRT or WebVTT. Short requests are served between the windows
of a long job. Segments carry the same keys on both paths; a request that names no language is English; on the
utterance path, an answer that is one of the model's stock phrases is replaced by an empty one when the VAD finds no
speech in the audio.

```bash
bash whisper/tools/serve.sh start        # holds the device lock until `serve.sh stop`
curl http://127.0.0.1:9000/v1/audio/transcriptions -F language=en -F file=@clip.wav
```

`clip.wav` stands for an audio file of your own.

To keep it running as a systemd service (`whisper/tools/serve_unit.sh` prints the unit), see
[docs/SERVER.md](docs/SERVER.md#running-as-a-systemd-service).

## Repository layout

| path | what |
|---|---|
| `whisper/sram_whisper.py` | the pipeline and its command line; start here |
| `whisper/sram_decoder.py`, `fused.py`, `vocab_prog.py`, `sram_fused.py` | decoder: arena, layer programs, vocabulary program |
| `whisper/enc_pipe.py`, `enc_variants.py`, `enc_*.py`, `feat_fast.py` | encoder trace, encoder programs, host features |
| `whisper/kernels/` | kernel sources (C++) for all custom programs |
| `whisper/vocab/` | the English keep lists made from the tokenizer; the keep lists and token counts made from datasets are copied here from `whisper/refdata` |
| `whisper/ts_rules.py`, `ts_test.py`, `ts_offline.py` | timestamp rules on the card: reference rule and bit-true model of the kernel, device tests, offline check |
| `whisper/serve.py`, `tools/serve.sh`, `tools/serve_unit.sh` | API server, start / stop, systemd unit |
| `whisper/longform.py`, `prep_helper.py`, `prep_client.py`, `vad_exact.py`, `decode_fast.py`, `split_model.py` | long audio: window / seek logic and output formats; host helper (decoding, exact parallel VAD) and its client |
| `whisper/mk_longtest.py` | builds long test recordings from FLEURS clips |
| `whisper/tools/` | job wrappers (`dev_batch.sh`, `cjob.sh`), comparison tools, validation chains, container setup, audio helpers for the server tests (`av_encode.py`, `pace_upload.py`) |
| `whisper/*_test.py`, `*_probe.py`, other `whisper/*.py` | tests of single programs, measurement probes, evaluation scripts ([docs/FILEMAP.md](docs/FILEMAP.md)) |
| `whisper/cer_debug/` | reference token ids of the validated state, copied here from `whisper/refdata`: `g28_*` (six FLEURS sets), `v17_*` (stress runs) |
| `whisper/refdata` | git submodule: the data repository `blackhole-whisper-data` (reference token ids, token counts and keep lists made from datasets; CC BY-SA 4.0) |
| `whisper/wt/ho/`, `whisper/wt/ev/` | scripts for the held-out corpora (fetch, prepare, evaluate) and for the English keep list |
| `tt-metal-dev/` | optional patches to tt-metal (trace placement) and the helper that builds it; not needed for the numbers above |
| `docs/` | setup, server, data and licences, file map |

Not in the repository: audio and datasets, model weights, and the author's lab notebook, run logs and batch scripts
of single runs. State names `vNN` in comments, file names and result labels (for example `v17_*` in
`whisper/cer_debug/`) are validated states of the pipeline during development; the repository holds the last of
them (named under "Results at a glance"); the earlier states are not in it. [docs/DATA.md](docs/DATA.md) says how
to fetch the data.

## Checking a change

Every change to the single-utterance pipeline that was meant to keep the output was accepted only if the token ids
stayed identical to the reference files. Changes that alter the text by design (the 8-bit number formats, the
English keep list, the stock-phrase guard, the long path's recovery and tidying) were accepted after paired
evaluations instead: on the six FLEURS sets, which were also used while developing them, and for the later changes
also on held-out public corpora or on the long test files. The chain for the first kind is available:

```bash
bash whisper/tools/validate.sh             # stress runs (loop, sampling, redo, two languages), both test sets,
                                           # timestamp rules (card against host rule at every token; ids)
bash whisper/tools/validate.sh six         # all six FLEURS sets against the reference ids
```

`validate.sh` exits 0 only if every stage passed: each run of the pipeline must exit 0 within its time-out, print its
`DONE` line with the expected number of clips and no `ERR` line, and match its reference exactly (same clips, same
order, identical ids; the sampling run is compared on its sampled ids, the forced-loop run must show the loop escape
acting); `dev_batch.sh` fails on a non-zero exit, a time-out or a card that is unhealthy after the job. Every run
writes into a new directory `whisper/out/validate/<date>-<time>-<pid>/`.

## Limits and open items

- The pipeline's command line (`sram_whisper.py`) uses the first 30 s of each clip and has no VAD: silence or noise
  alone gives a stock phrase, as the float32 model does. An utterance whose text needs more than 224 tokens is cut
  at that limit. The server's utterance path empties such an answer when the
  long path's VAD finds no speech; noise and very short cuts can still return a few characters, and a stock phrase
  really spoken too quietly for the VAD is emptied ([docs/SERVER.md](docs/SERVER.md#no-speech-on-the-utterance-path)).
- Long path: segment times only (no word timestamps), no `prompt`, no conditioning on the previous window's text,
  no language detection (the request names the language), greedy decoding. Speech that the VAD does not detect is
  not transcribed. Overlaps in time are removed from the output, but a partial repetition at a seam between two
  windows that do not overlap stays. The recovery steps that are on by default (per-span level normalisation, re-decoding of skipped
  speech; `gap_fill` in [docs/SERVER.md](docs/SERVER.md)) have thresholds chosen on a limited set of recordings;
  on three of sixteen public test files they made the result slightly worse. Recovery decodes some audio a second
  time, so text can appear twice or a correct text can be replaced; `tidy` removes a repeated recovery segment only
  when it overlaps its neighbour in time, and then also drops a repetition that was really spoken. A window whose
  whole text is a stock phrase ("Thank you.") gives no text on the long path, also when it was really spoken. Ogg
  Opus at 32 kbit/s costs up to a few points of error on hard recordings.
- Upload streaming and Ogg Opus decoding were tested on loopback with a paced client and with files made by libopus
  through PyAV; real network clients and other encoders were not tested. The parallel Opus decoder (the default,
  `--opus-workers 4`) compares 50 packets at each piece boundary: the first boundary against the sequential decoder
  that decoded the start of the stream, later ones against the neighbouring piece, at 48 kHz; on a fallback to
  sequential decoding the samples already handed on are checked (CRC-32) and a mismatch fails the job. The samples a
  piece hands on (up to the last one before a boundary), the last piece's end and the conversion to 16 kHz are not
  compared with anything (apart from the check on a fallback). That the samples equal those of sequential decoding
  (`--stream-upload off --opus-workers 0`) is argued from where FFmpeg's decoder resets its state and was tested on
  the CPU on the files named in [docs/SERVER.md](docs/SERVER.md); it is not proven. `--opus-workers 0` decodes
  sequentially.
- The server is meant for a trusted network ([docs/SERVER.md](docs/SERVER.md#limits)): there are no time-outs on
  requests or uploads, some limits are checked only after part of their cost is paid, an audio-prep helper that stops
  reading its input blocks the whole server.
- One server per host: `serve.sh` of one checkout treats a server or service started from another checkout on
  the same host as its own ([docs/SERVER.md](docs/SERVER.md#limits)).
- One card, one window at a time: long jobs and short requests share it. Batched decoding was measured but is a
  different mode and is not part of this pipeline.
- The kernels depend on tt-metal internals at one commit (`81a4413`); another commit will need work.
- The layout assumes a p150b (110 worker cores at 1350 MHz, 1.5 MB of L1 per core).
- Accuracy was checked on FLEURS (six sets, 6,851 clips) and on 500 clips each of six other public corpora
  (`whisper/wt/ho/`). The stock-phrase guard was tuned on one of them (VoxPopuli) and has not been evaluated on
  independent data of the same kind. The Japanese keep list leaves out Latin-letter tokens that are rare in Japanese
  Wikipedia; Japanese speech with such words (names, for example) was not evaluated separately.
- Open correctness questions in the default configuration, none of which has ever been observed to fail: the
  encoder's multicast traffic issues a broadcast without waiting for the acknowledgement of the previous one, a
  pattern that Tenstorrent's NoC documentation warns about for broadcasts with path reservation; in two encoder
  kernels (`efn_compute.cpp`, `eqs_compute.cpp`) the write that marks a weight slot as free is not ordered after
  the last unpack by anything provable from the source; the first token poll reads arena bytes that are lent to the
  encoder at that moment and relies on them not forming a valid record by chance; the NoC counters are used on the
  assumption that the request FIFO is disabled (it is set nowhere in tt-metal or firmware source; not read back on
  the device).
- Encoder variants other than the default (`fast12`) are kept for reference only; the older single-lane ones
  (`fast8k`, `fast8k2`, `fast8t`, `fast8n`) have a known flaw in how acknowledgements are counted. Do not use them.
- The patches in `tt-metal-dev/patches/` have been tested on one card and one workload and have not been reviewed
  by anyone else.

## Data, models and licences

Code in this repository: Apache-2.0 (`LICENSE`). The model (openai/whisper-large-v3-turbo) and all datasets are
downloaded from their publishers and are under their own licences; they are not in this repository. Nor are the
files made from them (keep lists, token counts, reference token ids and texts): they are in the separate data
repository `blackhole-whisper-data` under CC BY-SA 4.0, included as the git submodule `whisper/refdata`, whose
README names their sources ([docs/DATA.md](docs/DATA.md)). tt-metal is
Apache-2.0, Copyright Tenstorrent; `tt-metal-dev/patches/` are changes to tt-metal files and stay under its
licence, and a few files here contain code adapted from tt-metal. The long path re-implements rules of
openai-whisper (MIT) and transformers (Apache-2.0) and adapts VAD code of faster-whisper (MIT); the audio-prep
environment installs faster-whisper's Silero VAD model, PyAV / FFmpeg and onnxruntime from PyPI (`NOTICE`,
[docs/DATA.md](docs/DATA.md)).
