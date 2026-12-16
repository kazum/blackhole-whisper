# API server

`whisper/serve.py` puts an OpenAI-compatible HTTP endpoint in front of the pipeline, unchanged: English
(`keep_en_script`) and Japanese (`keep_ja_100`) in one process, default settings, one item on the card at a time.
Audio of up to 30 s goes through the pipeline in one pass (the utterance path); longer audio is split by voice
activity detection and decoded window by window in timestamp mode (the long path).

```bash
bash whisper/tools/serve.sh start                  # 127.0.0.1:9000; 10 - 15 s once the kernels are compiled
curl http://127.0.0.1:9000/health
curl http://127.0.0.1:9000/v1/models
curl http://127.0.0.1:9000/v1/audio/transcriptions -F language=en -F file=@clip.wav
curl http://127.0.0.1:9000/v1/audio/transcriptions -F language=ja -F response_format=verbose_json -F file=@clip.flac
curl http://127.0.0.1:9000/v1/audio/transcriptions -F language=en -F response_format=srt -F file=@meeting.ogg
bash whisper/tools/serve.sh status
bash whisper/tools/serve.sh stop                   # finishes the running item, closes the device, checks the card
```

Put the form fields before the file (as above): the server starts on a long upload while it is still arriving, and
a field that arrives after the file and differs from the server's default makes it start that work again
("Upload processed while it arrives" below). The OpenAI SDKs send the file last.

`clip.wav`, `clip.flac` and `meeting.ogg` stand for audio files of your own (a fetched FLEURS clip such as
`whisper/fleurs_en/f0000.wav` will do).

`serve.sh start` takes the device lock and keeps it until `stop`: `dev_batch.sh` jobs wait while the server runs.
Options after `start` go to `serve.py`:

| option | default | |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `9000` | bind address |
| `--language` | `en` | language of a request that names none |
| `--default-mode` | `auto` | `mode` of a request that names none |
| `--gap-fill` | `on` | recovery on the long path when a request has no `gap_fill` field (`on`, `off` or a list of parts) |
| `--stream-upload` | `on` | start the long path while a PCM WAV or Ogg Opus upload is still arriving (`off`: after the upload); the response is the same either way |
| `--opus-workers` | 4 | decoder worker processes for a mono Ogg Opus upload on the long path (`0`: sequential decoding only) |
| `--utterance-vad` | `phrase` | when the utterance path asks the VAD whether there was speech: `phrase`, `all` or `off` ("No speech on the utterance path" below) |
| `--max-upload-mb` | 2048 | larger uploads: 413 |
| `--max-audio-s` | 14400 | longer audio: 413, on both paths (below 30 it also lowers the utterance path's limit) |
| `--max-queue` | 64 | utterance requests waiting before 503 |
| `--max-long-jobs` | 8 | long jobs in progress before 503 (counted as in "Scheduling" below) |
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
| `mode` | `auto` (default): up to 30.0 s the utterance path, longer the long path; `utterance`: always the utterance path (longer -> 413); `long`: the long path also for short audio. With `--max-audio-s` below 30, audio longer than it gets 413 in every mode |
| `language` | `en` or `ja`; default `--language` (`en`). No language detection: `auto` -> 400 |
| `response_format` | `json` (default, `{"text": ...}`), `text`, `srt`, `vtt`, `verbose_json` (below) |
| `vad_filter` | `true` (default) or `false`. Long path: `false` = no VAD, the seek rule over the whole file (the model then writes text into long silences). Utterance path: `false` = the VAD is never asked |
| `vad_threshold` | Silero speech threshold, 0 < t < 1, default 0.35 |
| `vad_agc` | `true` (default): gain normalisation before the VAD |
| `vad_sequential` | `true`: diagnostic, the VAD as one sequential call after decoding (regions only at the end; recovery parts that need speech spans are not applied). With `vad_filter=false` no VAD runs (`server.vad.mode` `none`) |
| `gap_fill` | long path: `true` (all recovery parts), `false` (no recovery), or a comma list of `level,pre,phrase,fill,sparse`; default `--gap-fill`. See "Recovery" |
| `tidy` | long path: `true` (default) or `false` (the segments exactly as decoded). See "Output tidying" |
| `timestamp_granularities[]` | `segment` accepted; `word` -> 400 |
| `temperature` | absent or `0` |
| `batch_size`, `beam_size`, `model` | accepted and ignored (on the long path `batch_size` / `beam_size` are listed in `server.ignored`) |

Not supported, answered with 400: `prompt`, word timestamps, `condition_on_previous_text=true`, other temperatures,
`language=auto`. The utterance path ignores `gap_fill` and `tidy`. Other unknown fields are ignored; of a field sent
twice, the last one counts. A form field other than the file may hold at most 64 KiB (checked while it is read), and a
request may have at most 64 such fields; more gives 400.

`verbose_json` has `task`, `language` (`english` / `japanese`), `duration`, `text`, `segments` and `server`. The
segments carry the same keys in the same order on both paths: `id`, `seek`, `start`, `end`, `text`, `tokens`,
`temperature`, `compression_ratio`, `window`. `avg_logprob` and `no_speech_prob` are not given: the card returns token
ids only, and a made-up value would switch off a client's own checks.
- utterance path: one segment for the whole clip (`seek` 0, `window` 0, `temperature` and `compression_ratio` of the
  greedy pass or its fallback; when the stock-phrase guard replaced the text by its timestamp-mode pass, `temperature`
  0.0 and the `compression_ratio` of the returned text), `ids` (token ids including end of text), `server` (timings of
  the request in ms, the pipeline's metrics, `vad`: see "No speech on the utterance path"); `srt` / `vtt` give that
  one segment;
- long path: one or more segments per window; `seek` = the window's start in 10-ms frames, `temperature` 0.0 (one
  greedy timestamp-mode pass per window), `compression_ratio` of the window's text (shared by its segments),
  `tokens` including the timestamp tokens, `window` = index into `server.windows_detail`; `server` has the timing
  breakdown, counts, `recover`, `windows_detail`, `input`, `stream`, `tidy` and `ignored` (below).

| status | when |
|---|---|
| 400 | missing `file`, empty or too short audio (< 0.1 s), non-finite samples, unsupported language or parameter |
| 401 | wrong or missing key on a `/v1/` route, when a key is configured |
| 404 | unknown path or model id |
| 413 | `mode=utterance` and audio longer than 30 s (or than `--max-audio-s` when that is lower); audio longer than `--max-audio-s`; upload over `--max-upload-mb` |
| 415 | not decodable as audio (also when the prep helper is down and the format needs it) |
| 503 | starting, stopping (also long jobs in progress), queue or long-job limit reached, prep helper not available |
| 500 | an error on the card or in the device worker's loop (the server then stops: see "Failures"); a host-side error in one long job (that job only; the server goes on); the prep helper died during the job (it is started again) |

Errors have the form `{"error": {"message", "type", "param", "code"}}`. Silence only, on the long path, gives 200
with an empty text; on the utterance path see below.

`GET /v1/models`: `{"object": "list", "data": [{"id": "whisper-large-v3-turbo", "object": "model", "created",
"owned_by": "local"}]}` (`created` = the server's start); `GET /v1/models/whisper-large-v3-turbo` gives that object,
any other id 404.

`GET /health` (never needs a key): `status` (`starting`, `ok`, `stopping`, `failed`; HTTP 200 only when `ok`),
`languages`, `default_language`, `language_detection` (`false`), `model`, `default_mode`, `in_flight`, `waiting`,
`running`, `served`, `errors` (count per status), `uptime_s`, `startup` (s per phase), `long` (`active`, `served`,
`cancelled`, `failed` = 5xx, `rejected` = 4xx of long-path requests, `audio_s`, `ts_rules` = `card` or `host`,
`ts_undecided` = timestamp-mode tokens the host decided), `prep` (`state`, `pid`, `starts`), `stream` (`mode`,
`active`, `started`, `kept`, `restarted` and `not_started` with a count per reason), `utterance_vad` (`mode`,
`consulted`, `empty`, `kept`, `failed_open` per reason, `not_consulted`, `not_requested`).

**Failures.** A host-side error that belongs to one long job (preparing its window's samples, the seek and recovery
logic, the handling of a helper event, or an internal error of the helper such as the Opus fallback check below) fails
that job with 500; the helper is told to cancel the job, and the server goes on. An error in a call to the card, or in
the device worker's loop itself, leaves the card in an unknown state: the request whose item was on the card gets 500,
every other waiting request and long job gets 503, `/health` answers 503 (`stopping`), the device is closed and the
server process ends with exit status 1 (under systemd it is then restarted: "Running as a systemd service").

## No speech on the utterance path

The utterance path decodes without VAD, and for silence the model usually writes one of its stock phrases (the
list of the pipeline's guard, `STOCK_PHRASES` in `whisper/sram_whisper.py`). With `--utterance-vad phrase` (the
default) and `vad_filter=true`, the server checks such an answer: when the final text is a stock phrase, the prep
helper runs the long path's VAD (same model, `vad_threshold`, `vad_agc`, span and merge rules) on the samples the card
decoded, and if it finds no speech region the answer is empty (`text` "", `segments` [], `ids` []; `text` format: an
empty line; `srt` / `vtt`: no cues; `json`: `{"text": ""}`). Any other answer is returned without asking the helper.
The card's input is never changed. `server.vad` in `verbose_json`: `mode`, `filter`, `consulted`, `speech` (`true`,
`false`, or `null` = no verdict) and, when consulted, `regions`, `speech_s`, `max_prob`, `ms`, `wait_ms`. Without a
verdict (helper not available, VAD error, or none within 5 s of the card's answer) the card's answer is returned and
counted in `/health` (`failed_open`). The request log line ends with `vad=speech|EMPTY|failopen|skip|off`.

Checked on the FLEURS test sets, the held-out sets (seven samples of 500 clips from six corpora, [DATA.md](DATA.md))
and the two edge-case sets (`edge_en`, `edge_ja`: silence, noise, cuts shorter than 1 s, ...): the VAD was consulted for 24 clips and emptied 10 of them; none of
the 10 had a text equal to its reference (silences of 1 - 30 s, three cuts of 0.2 - 0.5 s, and one 0.55-s clip of
quiet speech whose answer was a stock phrase other than its one reference word). Every other clip gave the same ids
as without the check. 50-Hz hum, a 1-kHz tone and clicks also come back empty.

What it does not cover:
- Noise, and cuts shorter than about 1 s, can return two or three characters that are not a stock phrase; those are
  returned (for example 2 characters for 5 s of white noise).
- A stock phrase that was really spoken, too quietly for the VAD to find, is emptied. The test sets held one real
  stock phrase (an AMI clip shorter than 2 s); the VAD found its speech and it was kept. On the long path the
  `phrase` part of recovery drops a window whose whole text is a stock phrase without asking the VAD, so a really
  spoken "Thank you." alone in a window is lost there.
- Very quiet audio: FLEURS clips attenuated by 40 dB (below -93 dBFS) came back empty for 6 of 100 (16-bit WAV) and
  12 of 100 (float32 WAV); for none of them was the answer without the check the answer of the clip at full level.
  At 20 and 30 dB: none.
- `--utterance-vad all` asks the VAD on every request and empties every answer without a speech region: that loses
  real speech (11 of the 3,500 held-out clips with speech in their reference came back empty, one of them 6.7 s
  long) and is not a default. `off` never asks.

Cost: a request whose answer is not a stock phrase does not touch the helper (latency within run-to-run noise:
"Measurements"); a consulted 5-s silence took 21.1 ms at the client (verdict 5.8 ms after the card's answer), a
30-s silence 38.9 ms (19.3 ms after).

## The long path

**Audio preparation** (`whisper/prep_helper.py` with `decode_fast.py` and `vad_exact.py`; client side
`whisper/prep_client.py`). A helper process in its own Python environment, started by the server and kept warm,
decodes the upload to 16 kHz mono float32 in shared memory. The samples are those of PyAV with its
`AudioResampler`, bit for bit: PCM WAV at 16 kHz is converted by numpy directly from the file, other PCM WAV goes
through the resampler without a decoder, FLAC uses frame threads, and streams that need resampling (other rates,
stereo, compressed formats) are decoded in a separate decoder process (one is kept ready), so that decoding does not
compete with the VAD threads for Python's interpreter lock. Anything unexpected falls back to plain PyAV.

Decoded samples are then limited to full scale (+-1.0), on the utterance path as well; `server.input.clipped` (and
`clipped=` in the `LONG` log line) counts the samples changed. FFmpeg's Opus decoder can turn one packet into a burst
of up to about 2,200 x full scale lasting some 40 ms, and Whisper's log-mel features are scaled to the loudest value
of the window: inside speech such a burst empties the window. Measured on a 10-minute Japanese test recording (not
distributed) with a decoded burst copied into three speech segments: CER 16.20 % without the burst, 22.33 % with
it, 16.33 % with it limited to full scale. `server.input` also gives `input_rate`, `input_channels` and `codec`.

**Ogg Opus decoded in parallel** (`--opus-workers`, default 4). For a mono Ogg Opus stream the decoder process cuts
the packet sequence into pieces (1 s, then doubling up to 30 s) at points where FFmpeg's decoder state depends only
on the two packets before the cut (a CELT-only packet right after a SILK-only one, both TOC code 0, at least 3 bytes,
no side data), and worker processes decode them. Each piece decodes a pre-roll first. At the first boundary the
piece's first 50 packets must equal, bit for bit, the decoding of the same packets by the sequential decoder that
decoded the start of the stream; at every later boundary they must equal the previous piece's decoding of them; sample
counts and positions must match (the count only where the piece has an end). The comparison is of 48 kHz decoder
output, before the conversion to 16 kHz. Any mismatch, a worker error, a worker process that ends before it has
answered every piece sent to it, a worker (or the planner, once the whole file is there) that has used no CPU time
and sent nothing for 30 s, or an unusual stream (an empty packet before the end, side data other than on the first
and last packet, parameter changes, an invalid TOC) makes the job fall back to plain sequential decoding from the
start. The fallback skips the samples already handed on, but first checks that its own samples up to that point have
the same CRC-32 as those handed on; if they differ, or the sequential decoding is shorter, the job fails with 500
instead of returning a mixture of the two. The start of the stream is decoded by the plain code while the cut points
are found, and a stream without cut points (for example constant bit rate, 60-ms frames, DTX) is decoded that way
to the end; such streams measured as fast as with `--opus-workers 0`. The stream header is read through a file
object of its own: in earlier versions it was read through the decoder's, which made FFmpeg read the start of the
file a second time when a page boundary fell exactly at FFmpeg's read position (on a file constructed for this, 6.87 s
of audio came out twice with one worker, and different samples with four).

Tested on the CPU (decoder processes and the helper, without the card): on 48 Ogg Opus files every candidate cut point
was forced in turn, with the start of the stream stopped at the first cut so that every cut is a checked boundary and
the last piece is decoded by a worker: 814 candidates, 761 cuts made, 57 runs, and every run gave the samples of
sequential decoding, the last piece included. The helper of this version gave the same samples, VAD regions and errors
as the version before on 79 audio files (Ogg Opus and WAV: encoder settings, frame sizes, bit rates, damaged and
unusual streams, longer test files), with 0, 1 and 4 workers, complete and still-arriving uploads, VAD off (and on,
with 4 workers); the only difference was the constructed file above, which the earlier version decoded wrongly with 1
and 4 workers. Earlier, 720 piece plans over the test files had given the samples of sequential decoding (15
fallbacks, 5 files not taken), as had 70 format and encoder test files (among them bit rates of 6 - 128 kbit/s, voip /
lowdelay, frames of 2.5 - 60 ms, DTX, FEC, 48 kHz and stereo input, chained, truncated and damaged streams).

The limit of the design: the boundary check compares only the 50 packets after each boundary, which both neighbouring
pieces decode; the samples a piece hands on are not compared themselves. A sample that differs inside a piece is
therefore not detected, even the last one before a boundary (tests that changed one sample in the middle of a piece,
or its last sample, got it back without an error), and neither is a difference in the end of the last piece or in the
16 kHz samples. That the result equals sequential decoding (`--stream-upload off --opus-workers 0`) is argued from
FFmpeg's decoder being deterministic for identical packets and from a source reading of where its state is reset, and
was tested as above; it is not proven. Which boundaries are used depends on which pieces finish first, so it can vary
with load. `--opus-workers 0` decodes every Ogg Opus upload sequentially.

**Upload processed while it arrives** (`--stream-upload on`). Once 4 MB of the file part have arrived, or, for Ogg
Opus, once its complete pages hold more than 31 s of audio, the server writes the upload into shared memory as it
arrives. If the request so far (the fields received before the file plus the server's defaults) would take the long
path and the file is a PCM WAV whose header gives more than 31 s, or an Ogg Opus stream with more than 31 s so far
(or `mode=long`), the job starts at once: the helper decodes the growing file (it waits when it is ahead of the
upload), the VAD runs and the card decodes windows while the body is still arriving. When the body is complete, the
request is checked exactly as without streaming. The early work is kept only if the request leads to the long path
with the same language and parameters and the complete file passes these checks: for WAV the same header, data offset,
sample count and length; for Ogg Opus every byte a valid page of one Opus stream (CRC, BOS only first, EOS only last,
OpusHead first, nothing after EOS) and the same rate, channels and codec. Page sequence numbers, granule positions
and the presence of an EOS page are not checked, and the complete file is not decoded again for comparison: that it
decodes as it was streamed rests on FFmpeg reading such a page sequence the same way from a file and from a stream.
Otherwise the job is started again from the complete upload (`server.stream.restarted` says why). The response was
the same either way on the files tested; only the timing differs. Streamed: PCM WAV (s16 / s32 / f32 at 16 kHz or
other rates, mono or stereo; s24 only at 16 kHz mono) and single-stream Ogg Opus. Not streamed: FLAC, MP3, M4A and other containers (FFmpeg asks for the file size when it opens them), u8
WAV, chained or multi-stream Ogg, Ogg Vorbis / FLAC; they only skip a copy of the upload.

**VAD.** The helper normalises the gain (0.5 s moving RMS, target 0.05, gain 1 .. 16) and runs Silero VAD v6 as
shipped with faster-whisper (threshold 0.35, minimum silence 160 ms, padding 400 ms; spans less than 2 s apart form
one region), all as a pipeline while decoding goes on. The VAD is exact and parallel: the Silero model is split into
its per-window front end (STFT and convolutions, no state; run in pieces on `--vad-threads` threads) and its recurrent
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
(`vad_filter=false`, also together with `vad_sequential=true`) the whole file is one region.

**Output tidying** (`tidy`, default `true`; `longform.tidy`). Text, segments, SRT and WebVTT are made from the decoded
segments after three steps, on copies: (1) each segment's start and end are limited to its own window (a window
shorter than 30 s can name a time after its end); (2) of two neighbouring segments from different windows that
overlap in time, at least one of them from a recovery window (`S` / `F`), the recovery segment is dropped when its
whole normalised text (English words, Japanese characters; at least 1 word / 2 characters) repeats the end of the
segment before it or the start of the segment after it: the same audio decoded twice; (3) the segments in time
order, remaining overlaps trimmed (a segment starts where the one before it ends, or the one before it ends where it
starts). No other segment is removed, no text is edited, and decoding, windows and token ids are the same with
`tidy=false`. `server.tidy`: `on` and the counts `clamped` (step 1), `dropped` (step 2), `trimmed` (step 3; `split`
and `point` are its two rare cases); the `LONG` log line ends with `tidy=clamped/dropped/trimmed` when one of them is
not zero. On 151 saved long-path responses (24,062 segments; the public-corpus files of "Measurements" and recordings
that are not distributed) it removed all 52 overlapping pairs, dropped 6 segments, changed the order of segments in
1 response, and raised the error of none of the 61 responses that have a reference (they cover 19 files; one of the 6
dropped segments is in one of them). Not removed: partial repetitions at a seam between windows that do not overlap in
time (3 of 6,941 Japanese seams, each 2 characters). Step (2) also drops a repetition that was really spoken when it
overlaps a recovery segment in time; in step (3), rarely, a segment can be moved to a point after its own end.

**Scheduling.** The card runs one item at a time: an utterance request or one window of a long job. Waiting utterance
requests go first, so a short request waits for at most one window. Several long jobs take turns window by window, so
a steady stream of utterance requests holds long jobs back. A client that disconnects while its long job runs cancels
it: no further windows, and the helper ends the job's decoder process, if it has one, and that process's Opus workers
(SIGTERM, SIGKILL after 2 s). An utterance request whose client has gone is still decoded. `--max-long-jobs` counts
every long job that has not finished, also a job that started on an upload that is still arriving, except the
request's own such job: a request can get 503 while other uploads are still arriving (`/health` `long.active` does not
count those jobs). `systemctl stop` / `serve.sh stop` during a long job: the window on the card finishes, the job is
answered with 503.

**Timing breakdown** in `server` of `verbose_json` (seconds; `..._at_s` = from the start of the request) and one
`LONG` log line per job: `total_s`, `upload_parse_s`, `decode_s` (from the helper job's start, so for a streamed job
it includes the upload), `decoded_at_s`, `vad` (`mode`: `parallel`, `sequential` with `vad_sequential=true`, `none`
when that comes with `vad_filter=false`, while `vad_filter=false` alone still reports `parallel`; `cpu_s`,
`silero_cpu_s` / `silero_rnn_cpu_s` = front end / recurrent part, `first_region_at_s`, `last_region_at_s`,
`done_at_s`, `regions`, `check`), `features_s`, `card_encode_s`, `card_ts_pass_s`, `card_window_s`, `starved_s` (the
card idle, waiting for the helper or, when streamed, for the upload), `waiting_behind_others_s`, `first_window_at_s`,
`last_window_at_s`, `assembly_s`, `windows`, `tokens`, `stops`, `recover`, `audio_s_per_wall_s`, `input`, `stream`
(`mode`, `streamed`, `restarted`, `started_at_s`, `upload_end_at_s`, `verified_at_s`,
`first_window_before_upload_end_s`, `vad_done_after_upload_end_s`). `windows_detail` lists each window as `[start,
end, next, stop, rule, tokens, timestamp tokens]`; with recovery on, an eighth field says what the window was: `B` (a
window of the seek inside a VAD region; `A` without VAD), `S` (a thin segment decoded again), `F` (gap fill).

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
shows `"prep": {"state": "missing"}`, audio up to 30 s in libsndfile's formats works without the no-speech check,
and long audio is answered with 503.

## Access

The server binds to `127.0.0.1` by default. To serve other machines, start it with `--host 0.0.0.0` and set a key:

```bash
export ASR_API_KEY='<a long random string>'      # must not be empty: an empty value means no key
bash whisper/tools/serve.sh start --host 0.0.0.0
curl http://HOST:9000/v1/audio/transcriptions -H "Authorization: Bearer $ASR_API_KEY" -F language=en -F file=@clip.wav
```

With a key, every `/v1/` route (transcriptions and models) needs it; `/health` does not. There is no TLS, and the
server is meant for a trusted network: it has no time-outs on requests or uploads, it checks some limits only after
part of their cost is paid, an error message can contain internal details, and an audio-prep helper that stops
reading its input blocks it entirely (see "Limits"). For anything beyond a trusted network put a reverse proxy in
front of it that sets time-outs and size limits. Transcripts and file names are not logged unless
`--log-text` is given; each request logs one line with language, audio length, status and times.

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

On failure: a server that exits with an error (an error on the card or in the device worker's loop exits 1; a
host-side error in one long job does not end it) or is killed is restarted after 20 s (`Restart=on-failure`), at most
5 starts in 10 minutes (manual starts count too). Not restarted: exit 75 (card still unhealthy after a reset) and exit
78 (no such container). A start is refused (exit 1) while another server, for example one from `serve.sh start`, is
running; the unit then retries until the start limit is reached.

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

Loopback, one Blackhole p150b; client times include the upload. `whisper/serve_test.py` is the test client (`ident`,
`robust`, `api`, `auth`, `burst`); `whisper/tools/pace_upload.py` sends an upload at a fixed rate. Run it in the
container, for example `bash whisper/tools/cjob.sh 1800 "python3 /work/serve_test.py ident"`: it needs the container's
Python packages and the fetched FLEURS sets, and the container shares the host's network, so its default URL
`http://127.0.0.1:9000` reaches the server (`--url` takes plain `http://` URLs only). `robust` also uses the prep
environment and builds an upload one megabyte larger than the server's upload limit in memory (2 GB with the default
`--max-upload-mb 2048`). `ident`, `robust`, `api` and `auth` exit 0 only if all their checks passed; `burst --n 40
--conc 8` only prints the number of responses per status (`BURST 40 requests: {'200': 40}`) and always exits 0.

This version of the server and the helper was run on the card with `serve_test.py`: `ident` gave the reference ids on
650 / 650 Japanese and 647 / 647 English clips, `robust` passed 46 of 46 checks, `api` 34 of 34 and `auth` 7 of 7. A
further 185 requests (utterances, audio formats, Ogg Opus files complete and paced, form fields arriving late, truncated
and stalled uploads, two long jobs at once, long test files of 10 to 74 minutes in the response formats) were sent to
the version before and to this one: 184 responses were the same apart from their timing fields, and the remaining one
is the intended change (`vad_filter=false` with `vad_sequential=true`, which now gives what `vad_filter=false` alone
gives). The timings in the tables below were measured with earlier versions and were not repeated.

**Utterance path** (FLEURS test sets, one client):

| | English | Japanese |
|---|---|---|
| token ids against the in-process reference (`g28`) | 647 / 647 identical | 650 / 650 identical |
| client-observed time, median / p95 (200 clips, three rounds) | 17.7 / 21.4 - 21.6 ms | 19.3 - 19.4 / 23.4 ms |
| pipeline time inside the server (`wall_ms`), median | 15.0 ms | 16.2 - 16.3 ms |

The difference between client time and pipeline time is HTTP framing, multipart parsing, audio decoding and the
response. With several clients at once, utterance requests reach the card in the order in which their audio has been
received and decoded. Lossless 16 kHz mono files reach the pipeline as exactly the samples `soundfile.read` gives, so
the token ids are those of the batch tool, except that the server empties a stock-phrase answer without speech and
seeds the sampling fallback from the upload's bytes instead of the file name (all 1,297 FLEURS test clips gave
identical ids). Start-up:
10 - 15 s with compiled kernels, about 75 s the first time; the warm-up uses synthetic audio and covers every trace,
so no request pays for compilation or trace capture. Memory: the server process about 4.4 GB, the prep helper
0.1 - 1.3 GB; idle CPU below 1 %.

**Long path, client time** (s, upload included; recovery on; one long job at a time). The rates are request-body
rates: 117 MB/s is about what 1 GbE delivers, 11.7 MB/s about 100 Mbit/s. To repeat the English rows, with the test
file of "Accuracy" below:

```bash
bash whisper/tools/cjob.sh 300 "/opt/asr-prep/venv/bin/python -I /work/tools/av_encode.py /work/out/lt_en15m.wav /work/out/lt_en15m.ogg ogg libopus 32000"
python3 whisper/tools/pace_upload.py http://127.0.0.1:9000 whisper/out/lt_en15m.ogg whisper/out/r.json --rate 11.7 language=en
```

| file | unpaced | 117 MB/s | 11.7 MB/s |
|---|---|---|---|
| English test file (15.8 min, FLEURS), float32 WAV 60.7 MB, median of 3 | 1.137 | 1.176 | 5.288 |
| the same as Ogg Opus 32 kbit/s mono (2.1 MB, `av_encode.py` above), median of 3 | 1.180 | 1.194 | 1.193 |
| 74-minute Japanese test file (not distributed: a 60-minute recording followed by the first 14 minutes of the FLEURS-built Japanese test file), Ogg Opus 32 kbit/s mono 16 kHz, 16.15 MB, median of 3 | 5.552 | 5.547 | 5.567 |
| the same as 16 kHz WAV, 142 MB, median of 3 | 5.405 | | |
| 60-minute Japanese recording (not distributed), 16 kHz WAV, 115 MB, mean of 3 | 4.52 | 4.55 | 10.05 |
| the same, `--stream-upload off` | 4.74 | 5.61 | 14.45 |
| the same as 48 kHz stereo WAV, 690 MB, mean of 3 | 4.59 | 6.20 | 59.40 |
| the same as FLAC 16 kHz (not streamed), mean of 3 | 4.57 | 5.08 | 10.00 |
| the same as MP3 16 kHz (not streamed), mean of 3 | 4.51 | 4.98 | 9.45 |

- English test file: the device worker is busy 1.00 - 1.03 s of it (56 windows); unpaced, the first window is on the card
  0.08 - 0.09 s (WAV) and 0.12 - 0.13 s (Opus) after the request starts; at 11.7 MB/s the WAV upload takes 5.19 s, the first window
  starts after 0.43 s and the VAD is done 0.07 s after the upload ends.
- 74-minute Opus file: first window after 0.12 - 0.13 s, VAD done after 1.72 - 1.84 s, the device worker waiting for
  the helper 0.14 - 0.16 s (WAV 0.08 s); the device worker is busy about 5.2 - 5.3 s for 258 windows, about 20 ms per
  30-s window (encoder about 8 ms plus some 70 tokens of timestamp mode, and the host's features and window
  preparation between windows, during which the card is idle). Decoded Opus gives slightly different windows than
  the WAV (258 against 252); the rest of the difference to the WAV is the decoding of the audio before the first
  VAD region and CPU contention.
- 60-minute WAV at 11.7 MB/s: the first window starts 0.43 s after the request starts, the VAD ends 0.10 s after the
  upload ends. Receiving the 690-MB upload into shared memory takes 2.0 - 2.5 s; peak memory above idle for it:
  server +205 MB, helper +230 MB (with `--stream-upload off`: +1,525 / +900 MB).
- The same 60-minute recording as Ogg Opus 32 kbit/s (13.7 MB): 4.69 s unpaced.
- Every format gives the samples of plain PyAV + `AudioResampler`, and a streamed upload gives the response of the
  same file sent complete (checked on the files above and on the format test files, unpaced and paced).

Utterance requests during five back-to-back 74-minute Opus jobs (200 per language, `serve_test.py ident --limit 200`,
two sessions): ids identical; client time median 38.2 - 39.5 ms (en) / 40.0 - 41.7 ms (ja), p95 50.6 - 51.1 /
52.5 - 54.1 ms; one long job alone takes 5.56 - 5.57 s. Measured before the last two changes of the server (the
no-speech rule of the utterance path and output tidying); not repeated since.

**The timestamp pass on the card** costs little more per token than the default loop
([TIMESTAMP_RULES.md](TIMESTAMP_RULES.md)): 209.2 us (en) / 142.7 us (ja) against 202.1 / 139.5 us, plus 0.53 /
0.48 ms per pass; driven by the host it took 1345 / 621 us per token.

**For orientation**: faster-whisper (large-v3-turbo, fp16) on one V100 GPU behind an HTTP service took 24 - 26 s
for the 60-minute recording in its fastest settings (beam 5 sequential, or beam 1 batched), 49 - 53 s with beam 1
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
deterministic); `tidy` on or off gives the same numbers on all 16 files:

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

Ogg Opus at 32 kbit/s (`av_encode.py` as above) against the WAV, recovery on: FLEURS en test 5.23 % against 4.84 %,
FLEURS ja test 5.01 % against 5.20 %, no clip dropped; the Opus versions put 1 (en) / 2 (ja) units into the long
silences. On three Japanese test recordings with hard passages (not distributed) Opus cost 1.2 - 3.4 points of CER,
mostly as inserted text; the same streams decoded with libopus instead of FFmpeg's decoder scored within about one
point of FFmpeg's, inside the run-to-run spread of these files: most of the loss comes from the lossy encoding
(decoding and resampling were not separated further).

Cost of recovery: on 5 h of test audio 2.3 % more windows (973 instead of 951) and 0.8 % more tokens; on the
60-minute recording 204 windows instead of 195.

## Limits

- Utterance path: no VAD of its own. With the default `--utterance-vad phrase` silence gives an empty answer, but
  noise and very short cuts can still return a few characters, and a stock phrase that was really spoken too quietly
  for the VAD is emptied ("No speech on the utterance path"). `mode=long` puts short audio through the long path's
  VAD.
- Long path: segment-level timestamps only (no word timestamps), no previous-text conditioning, no prompt, no
  language detection, greedy decoding, no streaming of partial results. Speech that the VAD does not detect is not
  transcribed. Recovery decodes some audio a second time: text can appear twice, or a correct text can be replaced
  by a longer one (`sparse`) or dropped (`phrase` drops a window that is only a stock phrase, also a really spoken
  one). `tidy` leaves partial repetitions between windows that do not overlap in time, drops a really spoken
  repetition when it overlaps a recovery segment in time, and its dropping of repeated recovery segments was checked
  against a reference on one response only.
- SRT and WebVTT cue text: line breaks are kept but empty lines are removed (an empty line would end the cue),
  `-->` becomes `->` in SRT and `--&gt;` in WebVTT, and `<` becomes `&lt;` in WebVTT; `&` is left as it is, so a
  transcript that contains a character reference such as `&lt;` is shown by a WebVTT player as `<`.
- Stereo is mixed differently on the two paths: the mean of the channels on the utterance path, FFmpeg's
  unnormalised mix (louder) on the long path, so the same stereo file reaches the card at different levels.
- Upload streaming was tested on loopback with a paced client only, not with real network clients. Ogg Opus was
  tested with files made by libopus through PyAV; other encoders and recordings from real applications were not tested.
- One item on the card at a time; others wait in a queue. Long jobs were tested with up to two at once (results
  identical to their solo runs); recordings near the 4-h limit were not tested. The helper's memory was followed over
  36 requests, not beyond.
- The recovery thresholds were chosen on a limited set of recordings (above).
- If the process holding the lock on the host is killed, the server in the container keeps running without the
  lock; stop it with `serve.sh stop` before running device jobs.
- One server per host: `serve.sh` treats every `serve.sh run` process and every lock holder started by
  `serve.sh start` on the host as its own, whichever checkout or container they belong to. `start` refuses while any
  of them is alive, and `stop`, when its own container runs no server, ends them. Do not use `serve.sh` of a second
  checkout while another checkout's server or service runs.
- Meant for a trusted network. There are no time-outs on requests or uploads: a client that sends slowly, or stops
  sending, keeps its connection and its memory (and a long job its shared memory) for as long as it stays connected.
  Limits are checked after part of their cost is paid: the form fields (up to 64 of up to 64 KiB each) are read
  before the request is checked, audio is decoded up to just past the length limit before it is refused, and an
  upload is received and decoded before the queue limit is checked. Errors other than the HTTP ones can pass the
  exception's text to the client.
- An audio-prep helper that stops reading its input (hung, or stopped) blocks the server's event loop: no request is
  answered, `/health` included, until the helper is killed (it is then started again). A helper that dies is started
  again, within a limit on restarts; a failed first start is not retried.
