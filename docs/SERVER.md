# API server

`whisper/serve.py` puts an OpenAI-compatible HTTP endpoint in front of the pipeline, unchanged: English
(`keep_en_script`) and Japanese (`keep_ja_100`) in one process, default settings, one request on the card at a time.

```bash
bash whisper/tools/serve.sh start                  # 127.0.0.1:9000; about 15 s once the kernels are compiled
curl http://127.0.0.1:9000/health
curl http://127.0.0.1:9000/v1/audio/transcriptions -F file=@clip.wav -F language=en
curl http://127.0.0.1:9000/v1/audio/transcriptions -F file=@clip.flac -F language=ja -F response_format=verbose_json
bash whisper/tools/serve.sh status
bash whisper/tools/serve.sh stop                   # finishes the running request, closes the device, checks the card
```

`clip.wav` and `clip.flac` stand for audio files of your own (a fetched FLEURS clip such as
`whisper/fleurs_en/f0000.wav` will do).

`serve.sh start` takes the device lock and keeps it until `stop`: `dev_batch.sh` jobs wait while the server runs.
Options after `start` go to `serve.py` (`--host`, `--port`, `--language` = default language, `--max-upload-mb`,
`--max-queue`, `--min-seconds`, `--warmup-audio FILE`, `--log-text`). The log is `whisper/out/serve.log`
(`TT_SERVE_LOG`).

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
`systemctl stop` stops the server inside the container (the running request finishes, waiting ones get 503, the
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

Tested (2026-12-14, user unit, systemd 249): start, stop, restart, stop during start-up and during a burst of
requests, restart after the server was killed, waiting for the lock behind a `dev_batch.sh` job, refusal next to a
`serve.sh start` server, a missing container. Not tested: starting at boot, the system unit, the reset path of the
pre-check (the card was healthy every time).

## API

`POST /v1/audio/transcriptions` (multipart form):

| field | |
|---|---|
| `file` | required. Anything libsndfile decodes: WAV, FLAC, OGG (Vorbis, Opus), MP3, AIFF. Mixed to mono, resampled to 16 kHz when needed. At most 30.0 s. |
| `language` | `en` or `ja`; default from `--language` (`en`). No language detection. |
| `response_format` | `json` (default, `{"text": ...}`), `text`, `verbose_json` (text, language, duration, token ids, one segment for the whole clip, and `server`: timings of the request and the pipeline's metrics) |
| `model` | accepted, ignored |
| `temperature` | absent or `0` |

Not supported, answered with 400: `prompt`, `timestamp_granularities[]`, `srt` / `vtt`, other temperatures. Other
unknown fields are ignored; of a field sent twice, the last one counts.

| status | when |
|---|---|
| 400 | missing `file`, empty or too short audio (< 0.1 s), unsupported language or parameter |
| 401 | wrong or missing key, when a key is configured |
| 413 | audio longer than 30 s (it is not split), or upload over the size limit (64 MB) |
| 415 | not decodable as audio |
| 503 | starting, stopping, or more than 64 requests waiting |
| 500 | error in the pipeline; the server then stops, because the state of the card is unknown |

`GET /health`: `status` (`starting`, `ok`, `stopping`, `failed`), `in_flight`, `waiting`, `running`, `served`,
`errors`, `uptime_s`; HTTP 200 only when `ok`.

## Access

The server binds to `127.0.0.1` by default. To serve other machines, start it with `--host 0.0.0.0` and set a key:

```bash
export ASR_API_KEY='<a long random string>'      # must not be empty: an empty value means no key
bash whisper/tools/serve.sh start --host 0.0.0.0
curl http://HOST:9000/v1/audio/transcriptions -H "Authorization: Bearer $ASR_API_KEY" -F file=@clip.wav -F language=en
```

There is no TLS, and the server is meant for a trusted network: it has no time-outs on requests or uploads, it checks
some limits only after part of their cost is paid, and a 415 answer contains the audio decoder's error text (see
"Limits"). For anything beyond a trusted network put a reverse proxy in front of it that sets time-outs and size
limits. Transcripts and file names are not logged unless `--log-text` is given; each request logs one line with language, audio length, status
and times.

## What was measured (2026-12-14, loopback, one client, FLEURS test sets)

| | English | Japanese |
|---|---|---|
| token ids against the in-process reference (`g28`) | 647 / 647 identical | 650 / 650 identical |
| client-observed time, median / p95 / p99 | 17.9 / 22.1 / 25.8 ms | 19.4 / 24.9 / 28.5 ms |
| pipeline time inside the server (`wall_ms`), median | 15.3 ms | 16.4 ms |

The 3 ms on top of the pipeline are HTTP framing (0.6 ms), multipart parsing (1.0 ms), audio decoding (1.1 ms) and
response (0.2 ms). With 8 clients in parallel, requests reach the card in the order in which their audio has
been received and decoded (57 requests per second; the waiting time dominates). Start-up: 15 s with compiled kernels, about 75 s the first time. The warm-up
uses synthetic audio and covers every trace (each front-end length class, both languages, the redo, guard and
sampling paths), so no request pays for compilation or trace capture. Memory about 4.6 GB; idle CPU below 1 %.

Lossless files at 16 kHz mono reach the pipeline as exactly the samples `soundfile.read` gives, so the token ids are
those of the batch tool, except that the server seeds the sampling fallback from the upload's bytes instead of the
file name (the FLEURS test clips gave identical ids, table above). Other rates go through `soxr`; lossy formats are decoded by libsndfile.

## Limits

- One utterance of at most 30 s per request; no VAD, no long-form transcription, no timestamps, no streaming.
  Silence or noise alone returns a stock phrase, as the model does without VAD.
- One request on the card at a time; others wait in a queue.
- If the process holding the lock on the host is killed, the server in the container keeps running without the
  lock; stop it with `serve.sh stop` before running device jobs.
- One server per host: `serve.sh` treats every `serve.sh run` process and every lock holder started by
  `serve.sh start` on the host as its own, whichever checkout or container they belong to. `start` refuses while any
  of them is alive, and `stop`, when its own container runs no server, ends them. Do not use `serve.sh` of a second
  checkout while another checkout's server or service runs.
- Meant for a trusted network. There are no time-outs on requests or uploads: a client that sends slowly, or stops
  sending, keeps its connection and its memory for as long as it stays connected. Limits are checked after part of
  their cost is paid: a form field is read completely before its size limit is checked, and an upload is received
  and decoded before the queue limit is checked. A 415 answer passes the audio decoder's error text to the client.
- `whisper/serve_test.py` is the test client that produced the numbers above (`ident`, `robust`, `auth`, `burst`). Run
  it in the container, for example `bash whisper/tools/cjob.sh 1800 "python3 /work/serve_test.py ident"`: it needs the
  container's Python packages and the fetched FLEURS sets, and the container shares the host's network, so its default
  URL `http://127.0.0.1:9000` reaches the server.
