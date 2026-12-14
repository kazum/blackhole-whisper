# API server

`whisper/serve.py` puts an OpenAI-compatible HTTP endpoint in front of the pipeline, unchanged: English
(`keep_en_script`) and Japanese (`keep_ja_100`) in one process, default settings, one item on the card at a time.
Audio of up to 30 s goes through the pipeline in one pass (the utterance path); longer audio is split by voice
activity detection and decoded window by window in timestamp mode (the long path).

```bash
bash whisper/tools/serve.sh start                  # 127.0.0.1:9000; about 15 s once the kernels are compiled
curl http://127.0.0.1:9000/health
curl http://127.0.0.1:9000/v1/audio/transcriptions -F file=@clip.wav -F language=en
curl http://127.0.0.1:9000/v1/audio/transcriptions -F file=@clip.flac -F language=ja -F response_format=verbose_json
curl http://127.0.0.1:9000/v1/audio/transcriptions -F file=@meeting.m4a -F language=en -F response_format=srt
bash whisper/tools/serve.sh status
bash whisper/tools/serve.sh stop                   # finishes the running item, closes the device, checks the card
```

`clip.wav`, `clip.flac` and `meeting.m4a` stand for audio files of your own (a fetched FLEURS clip such as
`whisper/fleurs_en/f0000.wav` will do).

`serve.sh start` takes the device lock and keeps it until `stop`: `dev_batch.sh` jobs wait while the server runs.
Options after `start` go to `serve.py`:

| option | default | |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `9000` | bind address |
| `--language` | `en` | language of a request that names none |
| `--default-mode` | `auto` | `mode` of a request that names none |
| `--gap-fill` | `on` | recovery on the long path when a request has no `gap_fill` field (`on`, `off` or a list of parts) |
| `--max-upload-mb` | 2048 | larger uploads: 413 |
| `--max-audio-s` | 14400 | longer audio: 413 |
| `--max-queue` | 64 | utterance requests waiting before 503 |
| `--max-long-jobs` | 8 | long jobs in progress before 503 |
| `--min-seconds` | 0.1 | shorter audio: 400 |
| `--prep-python` | `/opt/asr-prep/venv/bin/python` | Python of the prep environment |
| `--vad-threads` | 6 | threads of the VAD's parallel part in the prep helper |
| `--warmup-audio FILE` | | also warm up on this file |
| `--log-text` | off | log file names and transcripts |
| `--vad-verify` | off | diagnostic: after each long job the helper also runs faster-whisper's own sequential VAD call and `server.vad` reports `probs_exact` / `verify_regions` |

The log is `whisper/out/serve.log` (`TT_SERVE_LOG`).

## API

`POST /v1/audio/transcriptions` (multipart form):

| field | |
|---|---|
| `file` | required. Utterance path: anything libsndfile decodes (WAV, FLAC, OGG Vorbis / Opus, MP3, AIFF), mixed to mono, resampled to 16 kHz with soxr when needed; other formats (M4A / AAC, MP4, WebM, ...) are decoded by the prep helper with PyAV. Long path: anything PyAV (FFmpeg) reads. At most `--max-audio-s` (4 h) and `--max-upload-mb` |
| `mode` | `auto` (default): up to 30.0 s the utterance path, longer the long path; `utterance`: always the utterance path (longer -> 413); `long`: the long path also for short audio |
| `language` | `en` or `ja`; default `--language`. No language detection |
| `response_format` | `json` (default, `{"text": ...}`), `text`, `srt`, `vtt`, `verbose_json` (below) |
| `vad_filter` | long path: `true` (default) or `false` (no VAD: the seek rule over the whole file; the model then writes text into long silences) |
| `vad_threshold` | Silero speech threshold, 0 < t < 1, default 0.35 |
| `vad_agc` | `true` (default): gain normalisation before the VAD |
| `vad_sequential` | `true`: diagnostic, the VAD as one sequential call after decoding (regions only at the end; recovery parts that need speech spans are not applied) |
| `gap_fill` | long path: `true` (all recovery parts), `false` (no recovery), or a comma list of `level,pre,phrase,fill,sparse`; default `--gap-fill`. Ignored on the utterance path. See "Recovery" |
| `timestamp_granularities[]` | `segment` accepted; `word` -> 400 |
| `temperature` | absent or `0` |
| `batch_size`, `beam_size`, `model` | accepted and ignored (on the long path `batch_size` / `beam_size` are listed in `server.ignored`) |

Not supported, answered with 400: `prompt`, word timestamps, `condition_on_previous_text=true`, other temperatures.
Other unknown fields are ignored; of a field sent twice, the last one counts.

`verbose_json`:
- utterance path: `text`, `language`, `duration`, `ids` (token ids), one segment for the whole clip, `server`
  (timings of the request in ms and the pipeline's metrics); `srt` / `vtt` give that one segment;
- long path: `text`, `language`, `duration`, `segments` (`id`, `start`, `end`, `text`, `tokens` including the
  timestamp tokens, `window`), `server` (timing breakdown, counts, `recover`, `windows_detail`, `ignored`).

| status | when |
|---|---|
| 400 | missing `file`, empty or too short audio (< 0.1 s), unsupported language or parameter |
| 401 | wrong or missing key, when a key is configured |
| 413 | `mode=utterance` and audio longer than 30 s; audio longer than `--max-audio-s`; upload over `--max-upload-mb` |
| 415 | not decodable as audio (also when the prep helper is down and the format needs it) |
| 503 | starting, stopping (also long jobs in progress), queue or long-job limit reached, prep helper not available |
| 500 | error in the pipeline (the server then stops, because the state of the card is unknown), or the prep helper died during the job (it is started again) |

Silence only, on the long path, gives 200 with an empty text.

`GET /health`: `status` (`starting`, `ok`, `stopping`, `failed`; HTTP 200 only when `ok`), `in_flight`, `waiting`,
`running`, `served`, `errors`, `uptime_s`, `startup`, `long` (`active`, `served`, `cancelled`, `failed` = 5xx,
`rejected` = 4xx of long-path requests, `audio_s`, `ts_rules` = `card` or `host`, `ts_undecided` = timestamp-mode
tokens the host decided), `prep` (`state`, `pid`, `starts`).

## The long path

**Audio preparation** (`whisper/prep_helper.py` with `decode_fast.py` and `vad_exact.py`; client side
`whisper/prep_client.py`). A helper process in its own Python environment, started by the server and kept warm,
decodes the upload to 16 kHz mono float32 in shared memory. The samples are those of PyAV with its
`AudioResampler`, bit for bit: PCM WAV at 16 kHz is converted by numpy directly from the file, other PCM WAV goes
through the resampler without a decoder, FLAC uses frame threads, and streams that need resampling (other rates,
stereo, compressed formats) are decoded in a separate decoder process (one is kept ready), so that decoding does not
compete with the VAD threads for Python's interpreter lock. Anything unexpected falls back to plain PyAV.

The helper then normalises the gain (0.5 s moving RMS, target 0.05, gain 1 .. 16) and runs Silero VAD v6 as shipped
with faster-whisper (threshold 0.35, minimum silence 160 ms, padding 400 ms; spans less than 2 s apart form one
region), all as a pipeline while decoding goes on. The VAD is exact and parallel: the Silero model is split into its
per-window front end (STFT and convolutions, no state; run in pieces on `--vad-threads` threads) and its recurrent
part (LSTM and output head; run once, in order, carrying its state), so the speech probabilities equal
faster-whisper's own sequential call bit for bit. The post-processing is faster-whisper's `get_speech_timestamps`,
run incrementally; a region is sent to the server as soon as it is final (the VAD has seen 5 s past its end). At
the end the whole-file result is computed again from the same speech probabilities and reported as
`server.vad.check` (streamed regions = whole-file regions); a mismatch is only reported, the response is still 200.

**Decoding** (`whisper/longform.py`, no ttnn). Inside each region the card decodes 30-s windows in timestamp mode
(the timestamp rules run on the card: [TIMESTAMP_RULES.md](TIMESTAMP_RULES.md)); the next window starts at the last
complete timestamp pair, as openai-whisper's `transcribe()` seeks after a normal ending; segment times are the
timestamp tokens plus the window's position. A window that ends without progress, hits the token limit or loops
moves on by this server's own rule (at least 1 s); there is no no-speech skip. A segment with a time span but empty
text is kept in `verbose_json` (SRT and WebVTT skip it). The card starts on the first region while the VAD of the rest still runs. Without VAD
(`vad_filter=false`) the whole file is one region.

**Scheduling.** The card runs one item at a time: an utterance request or one window of a long job. Waiting
utterance requests go first, so a short request waits for at most one window. Several long jobs take turns window
by window, so a steady stream of utterance requests holds long jobs back. A client that disconnects while its long
job runs cancels it; an utterance request whose client has gone is still decoded. `systemctl stop` / `serve.sh stop` during a long job: the
window on the card finishes, the job is answered with 503.

**Timing breakdown** in `server` of `verbose_json` (seconds; `..._at_s` = from the start of the request) and one
`LONG` log line per job: `total_s`, `upload_parse_s`, `decode_s`, `decoded_at_s`, `vad` (`cpu_s`,
`silero_cpu_s` / `silero_rnn_cpu_s` = front end / recurrent part, `first_region_at_s`, `last_region_at_s`,
`regions`, `check`), `features_s`, `card_encode_s`, `card_ts_pass_s`, `card_window_s`, `starved_s` (the card idle,
waiting for the helper), `waiting_behind_others_s`, `first_window_at_s`, `assembly_s`, `windows`, `tokens`,
`stops`, `recover`, `audio_s_per_wall_s`. `windows_detail` lists each window as `[start, end, next, stop, rule,
tokens, timestamp tokens]`; with recovery on, an eighth field says what the window was: `B` (a window of the seek
inside a VAD region; `A` without VAD), `S` (a thin segment decoded again), `F` (gap fill).

## Recovery (`gap_fill`, default on)

Without recovery (`gap_fill=false`) the long path loses quiet speech next to loud speech in the same window, and
sometimes a whole window turns into one of the model's stock phrases. Five host-side additions, all on by default,
recover most of it. None of them changes the pipeline or the seek rule; they change what the card hears and add a
few windows:

| part | what it does | not applied when |
|---|---|---|
| `level` | the card hears the audio with one gain per VAD speech span (span RMS brought to 0.05, gain 1 .. 30, interpolated between spans); without it only the VAD sees gain-normalised audio | no VAD speech spans: `vad_filter=false`, `vad_sequential=true` |
| `pre` | each region starts 0.5 s earlier (never before the end of the previous region) | `vad_filter=false` (no regions) |
| `phrase` | a window whose whole text is a stock phrase (the utterance path's guard list) gives no segments, also when the phrase was really spoken | always applied |
| `sparse` | a segment that covers at least 4 s of VAD speech with fewer than 5.0 (en) / 2.0 (ja) characters per speech second is decoded again span by span; the new text replaces it if it is longer and not a stock phrase | as `level` |
| `fill` | a VAD speech span covered less than half by segments is decoded again as a whole, including the parts that already have text (spans less than 1 s apart grouped, up to 0.4 s of padding, not past the neighbouring segments); empty or stock-phrase output is dropped | as `level` |

`server.recover` in `verbose_json`: `parts` (in use), `not_applied` (parts asked for that the request could not use),
`regions_without_speech`, `extra_windows` (`S` + `F`), and counts (`phrase_windows`, `sparse_segments`,
`sparse_replaced`, `fill_units`, `fill_used`, `fill_empty`, `fill_phrase_dropped`). The `LONG` log line carries
`recover=` and `extra_windows=`. With `pre`, the first segment of a region can start up to 0.5 s earlier than
without it.

## The prep environment

The long path and the formats libsndfile cannot read need the prep environment `/opt/asr-prep` in the container:
its own Python 3.12.14 (installed by `uv`) with PyAV, onnxruntime, onnx and faster-whisper (for its Silero model and
VAD functions), pinned in `whisper/tools/requirements-prep.txt`; it does not touch the pipeline's `/opt/venv`.
`tools/make_container.sh` creates it ([SETUP.md](SETUP.md)); for a container made without it:

```bash
docker exec ttw bash /work/tools/make_prep_env.sh
```

The script also builds the split VAD model into `/opt/asr-prep/venv/share/silero_split` with
`whisper/split_model.py`, from the `silero_vad_v6.onnx` inside the installed faster-whisper package (nothing is
downloaded for it). It checks the model's structure and requires the two parts to give the full model's output bit
for bit on 6,000 test windows; it ends with a line `prep env ok: av ... onnxruntime ... numpy ... onnx ...`. Run on
an existing environment without the split model, it installs the packages of the list and builds the split; an
environment that has the split is left as it is (the packages are not checked against the list). The helper refuses to
start if the split was made from another model file. Without the environment the server still starts: `/health`
shows `"prep": {"state": "missing"}`, audio up to 30 s in libsndfile's formats works, and long audio is answered with
503.

## Access

The server binds to `127.0.0.1` by default. To serve other machines, start it with `--host 0.0.0.0` and set a key:

```bash
export ASR_API_KEY='<a long random string>'      # must not be empty: an empty value means no key
bash whisper/tools/serve.sh start --host 0.0.0.0
curl http://HOST:9000/v1/audio/transcriptions -H "Authorization: Bearer $ASR_API_KEY" -F file=@clip.wav -F language=en
```

There is no TLS, and the server is meant for a trusted network: it has no time-outs on requests or uploads, it checks
some limits only after part of their cost is paid, an error message can contain internal details, and an audio-prep
helper that stops reading its input blocks it entirely (see "Limits"). For anything beyond a trusted network put a
reverse proxy in front of it that sets time-outs and size limits. Transcripts and file names are not logged unless `--log-text` is given; each request logs one line with language, audio length, status
and times.

## Running as a systemd service

`tools/serve_unit.sh` prints a unit file that runs the server under systemd (`serve.sh run` in the foreground). It
writes the absolute path of `serve.sh` into the unit, so generate it again after moving the repository. The unit name
`tt-whisper-asr` and its environment file `~/.config/tt-whisper-asr/env` are fixed: there is one such unit per user
account, and a unit generated from a second checkout and saved under that name replaces the first one's.

```bash
mkdir -p ~/.config/systemd/user
bash whisper/tools/serve_unit.sh > ~/.config/systemd/user/tt-whisper-asr.service
systemctl --user daemon-reload
systemctl --user enable --now tt-whisper-asr     # returns once /health says "ok"
loginctl enable-linger "$USER"                   # once, if not set: start at boot without a login session
```

Optional environment file `~/.config/tt-whisper-asr/env` (create it with mode 600 when it holds a key):

```
TT_SERVE_OPTS=--host 0.0.0.0 --port 9000
ASR_API_KEY=...
TT_CONTAINER=ttw
```

`TT_SERVE_OPTS` goes to `serve.py` (same options as `serve.sh start`); without the file the server binds
127.0.0.1:9000 with no key.

```bash
systemctl --user start tt-whisper-asr
systemctl --user stop tt-whisper-asr
systemctl --user restart tt-whisper-asr
systemctl --user status tt-whisper-asr
journalctl --user -u tt-whisper-asr -f           # server output; it is also appended to whisper/out/serve.log
systemctl --user reset-failed tt-whisper-asr     # after "start request repeated too quickly"
```

What `serve.sh run` does: wait for the docker daemon (`TT_SERVE_DOCKER_WAIT`, 300 s), `docker start` the
container if it exists but is stopped (it never creates or removes one), take the device lock
(`TT_SERVE_LOCK_WAIT`, 1800 s in the unit), check the card as `dev_batch.sh` does and reset it once with
`tt-smi -r 0` if it is not healthy (`TT_SERVE_PRECHECK=0` skips the check), then run `serve.py` in the foreground.
`systemctl stop` stops the server inside the container (the running item finishes, waiting requests get 503, the
device is closed) and checks the card afterwards.

On failure: a server that exits with an error (a pipeline exception exits 1) or is killed is restarted after 20 s
(`Restart=on-failure`), at most 5 starts in 10 minutes (manual starts count too). Not restarted: exit 75 (card
still unhealthy after a reset) and exit 78 (no such container). A start is refused (exit 1) while another server,
for example one from `serve.sh start`, is running; the unit then retries until the start limit is reached.

The service holds the device lock for as long as it runs: stop it before running measurement jobs
(`dev_batch.sh` waits otherwise), and start it again afterwards. The lock is a file in the checkout
(`<repository>/.device.lock`; `TT_DEVICE_LOCK` names another one): two checkouts that use the same card must set
`TT_DEVICE_LOCK` to the same file, for the service as well (environment file above), or they do not exclude each
other. While the service is active, `serve.sh start`
refuses to start a second server; `serve.sh status` and `serve.sh stop` work for it as well (a `stop` by hand ends
the unit as inactive).

For a system unit instead, `bash whisper/tools/serve_unit.sh --system` prints one that runs as the current user,
is ordered after `docker.service`, reads `/etc/tt-whisper-asr.env` and is wanted by `multi-user.target`; install it
as root in `/etc/systemd/system/`.

Tested with a user unit (systemd 249): start, stop, restart, stop during start-up and during a burst of requests,
restart after the server was killed, waiting for the lock behind a `dev_batch.sh` job, refusal next to a
`serve.sh start` server, a missing container. Not tested: starting at boot, the system unit, the reset path of the
pre-check (the card was healthy every time).

## Measurements

Loopback, one Blackhole p150b, host otherwise quiet; client times include the upload. `whisper/serve_test.py` is the
test client (`ident`, `robust`, `auth`, `burst`). Run it in the container, for example `bash whisper/tools/cjob.sh
1800 "python3 /work/serve_test.py ident"`: it needs the container's Python packages and the fetched FLEURS sets, and
the container shares the host's network, so its default URL `http://127.0.0.1:9000` reaches the server. `robust` also
uses the prep environment and builds an upload one megabyte larger than the server's upload limit in memory (2 GB with
the default `--max-upload-mb 2048`).

**Utterance path** (FLEURS test sets, one client):

| | English | Japanese |
|---|---|---|
| token ids against the in-process reference (`g28`) | 647 / 647 identical | 650 / 650 identical |
| client-observed time, median / p95 | 17.7 / 22.0 ms | 19.3 / 24.7 ms |
| pipeline time inside the server (`wall_ms`), median | 15.3 ms | 16.4 ms |

The 3 ms on top of the pipeline are HTTP framing (0.6 ms), multipart parsing (1.0 ms), audio decoding (1.1 ms) and
response (0.2 ms). With 8 clients in parallel, utterance requests reach the card in the order in which their audio
has been received and decoded (57 requests per second; the waiting time dominates). Lossless 16 kHz mono files
reach the pipeline as exactly the samples `soundfile.read` gives, so the token ids are those of the batch tool,
except that the server seeds the sampling fallback from the upload's bytes instead of the file name (the FLEURS test
clips gave identical ids, table above). Start-up: about 15 s with compiled kernels,
about 75 s the first time; the warm-up uses synthetic audio and covers every trace, so no request pays for
compilation or trace capture. Memory about 4.6 GB; idle CPU below 1 %.

**Long path, a 60-minute Japanese recording (not distributed)**, 16 kHz WAV, three runs each:

| | recovery on | recovery off |
|---|---|---|
| client time | 4.69 - 4.73 s (about 765x real time) | 4.36 - 4.37 s |
| windows / tokens | 204 / 14,014 | 195 / 13,894 |

Breakdown with recovery on: upload 0.15 s; decoding done after 0.35 - 0.38 s; first window on the card after
0.26 - 0.29 s; VAD done after 1.28 - 1.31 s (7.2 - 7.4 CPU s); device worker busy 4.27 - 4.28 s (host features 0.34 s,
timestamp passes 3.71 s, encoder and the rest of the window); device worker waiting for the helper 0.07 - 0.09 s.
About 21 ms per window (encoder about 8 ms plus about 70 tokens at 145 us, and the host's features and window
preparation between windows, during which the card is idle). The same audio in other formats,
recovery on: FLAC / MP3 / M4A at 16 kHz 4.45 - 4.65 s; MP3 / M4A at 44.1 / 48 kHz stereo 4.66 - 4.86 s (card idle
0.13 - 0.36 s); WAV at 44.1 / 48 kHz stereo 5.47 / 5.56 s (of which 0.8 s parsing the 600 MB upload). Every format
gives the samples of plain PyAV + `AudioResampler` (checked: the same windows and text as with plain PyAV decoding).

Utterance requests during the 60-minute job (400 requests of `serve_test.py ident --limit 200` started 1 s after
it): ids identical; client time median / p95 / max 20.1 / 48.7 / 70.2 ms (en), 21.6 / 50.2 / 57.9 ms (ja); the long
job took 7.73 s instead of 4.7 s. A 15-minute English file (FLEURS, below): 1.24 s with recovery, 1.16 s without.

**The timestamp pass on the card** costs little more per token than the default loop
([TIMESTAMP_RULES.md](TIMESTAMP_RULES.md)): 209.2 us (en) / 142.7 us (ja) against 202.1 / 139.5 us, plus 0.53 /
0.48 ms per pass; driven by the host it took 1345 / 621 us per token.

**For orientation**: faster-whisper (large-v3-turbo, fp16) on one V100 GPU behind an HTTP service took 24 - 26 s
for the same 60-minute file in its fastest settings (beam 5 sequential, or beam 1 batched), 49 - 53 s with beam 1
sequential, and 87 s with word timestamps (a different engine of that service). These are server-side processing times with different decoder settings
(beam search, batching), so the work is not the same.

**Accuracy on long files built from public corpora.** Each file is made by `whisper/mk_longtest.py` from the clips
of one set: clips in their list order (from `--offset`), random gaps of 0.2 - 3 s, four silences of 20 - 60 s, a
random gain per clip of `--gain-lo` .. 0 dB, about 75 % speech, 15 min (AMI 10 min); the table gives language and
options of `python3 /work/mk_longtest.py <lang> <clips dir> <out.wav> <out.json> [options]`, the clips directory
being under `/work/`. Error = edit distance of the
whole output, aligned to the concatenated references (English words / Japanese characters, after normalisation);
a clip counts as dropped when the whole-file alignment assigns it fewer output units than 30 % of its reference
length (matches, substitutions and insertions inside the clip count): a coverage measure, not word recall. "Alone" = every
clip sent on its own through the utterance path. Error in % / dropped clips; one run each (the output is
deterministic):

| set (clips dir) | `mk_longtest.py` arguments | alone | recovery off | recovery on |
|---|---|---|---|---|
| FLEURS en test (`fleurs_en`) | `en` | 4.38 | 9.08 / 3 | 4.84 / 0 |
| FLEURS ja test (`fleurs_ja`) | `ja` | 4.59 | 8.03 / 1 | 5.20 / 0 |
| FLEURS en test, other clips (`fleurs_en`) | `en --seed 2 --offset 80` | 5.04 | 9.88 / 3 | 4.36 / 0 |
| FLEURS ja test, other clips (`fleurs_ja`) | `ja --seed 2 --offset 60` | 4.84 | 5.32 / 0 | 5.14 / 0 |
| FLEURS en dev (`fleurs_en_dev`) | `en --seed 11` | 4.11 | 5.73 / 0 | 4.61 / 0 |
| FLEURS ja dev (`fleurs_ja_dev`) | `ja --seed 11` | 4.60 | 4.53 / 0 | 4.02 / 0 |
| FLEURS en dev, other clips (`fleurs_en_dev`) | `en --seed 21 --offset 90` | 6.06 | 10.63 / 2 | 6.46 / 0 |
| FLEURS ja dev, other clips (`fleurs_ja_dev`) | `ja --seed 21 --offset 60` | 3.82 | 4.71 / 0 | 4.05 / 0 |
| FLEURS en train, gains to -28 dB (`fleurs_en_train`) | `en --seed 26 --gain-lo -28` | 3.91 | 3.91 / 0 | 4.26 / 0 |
| FLEURS ja train, gains to -28 dB (`fleurs_ja_train`) | `ja --seed 26 --gain-lo -28` | 3.43 | 3.72 / 0 | 3.29 / 0 |
| LibriSpeech test-other (`heldout/en_ls_other`) | `en --seed 24` | 4.35 | 5.51 / 0 | 5.46 / 0 |
| VoxPopuli en (`heldout/en_voxpopuli`) | `en --seed 12` | 9.24 | 9.36 / 0 | 10.01 / 0 |
| AMI (`heldout/en_ami`) | `en --seed 13 --minutes 10` | 21.35 | 25.54 / 3 | 22.32 / 0 |
| ReazonSpeech (`heldout/ja_reazon`) | `ja --seed 12` | 14.28 | 14.41 / 7 | 10.21 / 5 |
| Common Voice 8 ja (`heldout/ja_cv8`) | `ja --seed 22` | 12.57 | 11.11 / 0 | 11.23 / 0 |
| JSUT (`heldout/ja_jsut`) | `ja --seed 23` | 5.93 | 6.85 / 0 | 5.46 / 0 |

- Dropped clips on these 16 files: 19 without recovery, 5 with it (all on ReazonSpeech). Recovery makes three files worse (FLEURS en train +0.35 points, VoxPopuli +0.65, Common Voice +0.12:
  re-decoded segments that are longer but not better). No text inside the long silences, with recovery on or off (as
  far as the scoring can tell: it places each output unit by an estimate of its time).
- The recovery settings were chosen on the first four files and three recordings that are not distributed; the
  `sparse` thresholds also looked at FLEURS dev (seed 11), VoxPopuli, AMI and ReazonSpeech. The other seven files
  (FLEURS dev with offsets, FLEURS train, LibriSpeech, Common Voice, JSUT) were made after the settings were fixed.
  On those seven files alone recovery lowered the error on 5 and raised it on 2; paired clip bootstrap -0.67 points
  (95 % interval -0.99 .. -0.36) for Japanese, -1.21 (-2.93 .. +0.04, which includes zero) for English.
- Rebuilding: the FLEURS files come out sample for sample the same from the sets that `whisper/fetch_fleurs.py`
  downloads (checked for four of them; the WAV files themselves are not byte for byte the same, because their
  header carries a time stamp). The other sets are fetched and prepared by `whisper/wt/ho/` (`fetch.py`,
  `prep_sets.py`); the dataset revisions are not pinned there, so the exact files can only be rebuilt while the
  published data stays the same. The scoring script is not in the repository; the definition above is what it
  computes.
- The "recovery off" column was measured with an earlier, approximate parallel VAD. The exact VAD moves one region
  or speech-span boundary by one 32-ms VAD window on three of these files (FLEURS ja dev, FLEURS ja train, Common
  Voice); their "recovery on" values are measured with the exact VAD, their "off" values are not re-measured.

Cost of recovery: on 5 h of test audio 2.3 % more windows (973 instead of 951) and 0.8 % more tokens; on the
60-minute recording about 0.34 s (8 %).

## Limits

- Utterance path: silence or noise alone returns a stock phrase, as the model does without VAD (the long path has
  VAD; `mode=long` uses it for short audio too).
- Long path: segment-level timestamps only (no word timestamps), no previous-text conditioning, no prompt, no
  language detection, greedy decoding, no streaming of partial results. Speech that the VAD does not detect is not
  transcribed. Processing starts once the upload has been received completely. Recovery decodes some audio a second
  time: text can appear twice, or a correct text can be replaced by a longer one (`sparse`) or dropped (`phrase`
  drops a window that is only a stock phrase, also a really spoken one).
- SRT and WebVTT text is not escaped: a transcript that contains `-->`, `<`, `&` or an empty line gives an invalid
  subtitle file.
- One item on the card at a time; others wait in a queue. Long jobs were tested with up to two at once (results
  identical to their solo runs); recordings near the 4-h limit were not tested.
- The recovery thresholds were chosen on a limited set of recordings (above).
- If the process holding the lock on the host is killed, the server in the container keeps running without the
  lock; stop it with `serve.sh stop` before running device jobs.
- One server per host: `serve.sh` treats every `serve.sh run` process and every lock holder started by
  `serve.sh start` on the host as its own, whichever checkout or container they belong to. `start` refuses while any
  of them is alive, and `stop`, when its own container runs no server, ends them. Do not use `serve.sh` of a second
  checkout while another checkout's server or service runs.
- Meant for a trusted network. There are no time-outs on requests or uploads: a client that sends slowly, or stops
  sending, keeps its connection and its memory for as long as it stays connected. Limits are checked after part of
  their cost is paid: a form field is read completely before its size limit is checked, and an utterance upload is
  received and decoded before the queue limit is checked. Errors other than the HTTP ones pass the exception's text
  to the client.
- An audio-prep helper that stops reading its input (hung, or stopped) blocks the server's event loop: no request is
  answered, `/health` included, until the helper is killed (it is then started again). A helper that dies is started
  again, within a limit on restarts; a failed first start is not retried.
