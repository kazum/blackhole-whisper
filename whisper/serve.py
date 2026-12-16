"""OpenAI-compatible transcription server for the Blackhole Whisper pipeline (sram_whisper.SramWhisper).

Start (inside the container, cwd /tt; normally through tools/serve.sh start|stop|status|run):
  python3 /work/serve.py [--host 127.0.0.1] [--port 9000] [--language en] [--default-mode auto] [--max-upload-mb 2048]
                         [--max-audio-s 14400] [--max-queue 64] [--max-long-jobs 8] [--min-seconds 0.1]
                         [--prep-python /opt/asr-prep/venv/bin/python] [--vad-threads 6] [--warmup-audio FILE] [--log-text]
                         [--stream-upload on|off] [--opus-workers 4] [--utterance-vad phrase|all|off]
  Environment ASR_API_KEY (optional): if set, every /v1/* request (transcriptions and models) needs
  "Authorization: Bearer <key>"; /health never does.

API
  POST /v1/audio/transcriptions   multipart/form-data
    file             required. Short path: audio that libsndfile decodes from memory (WAV, FLAC, OGG Vorbis / Opus, MP3,
                     AIFF, ...), mixed to mono (channel mean), resampled to 16 kHz with soxr (quality HQ) only when the
                     rate differs: a 16 kHz mono file reaches the pipeline with exactly the samples
                     soundfile.read(path, dtype="float32") gives. What libsndfile cannot read (m4a, mp4, webm, ...) is
                     decoded by the prep helper (PyAV); not decodable at all -> 415. Shorter than --min-seconds or no
                     samples -> 400; upload larger than --max-upload-mb -> 413; non-finite samples -> 400.
    mode             auto (default --default-mode): audio of at most 30.0 s -> utterance path (one pass, as before),
                     longer -> long path; utterance: always the utterance path (longer than 30.0 s -> 413);
                     long: the long path also for short audio
    language         ja | en (default --language, en); anything else (also "auto") -> 400. No language detection: a
                     request that names no language is decoded as the default language.
    model            accepted and ignored
    response_format  json (default: {"text": ...}) | text (text/plain) | srt | vtt | verbose_json
                     segment keys on both paths, in this order: id, seek, start, end, text, tokens, temperature,
                      compression_ratio, window. avg_logprob and no_speech_prob are NOT given: the card returns token ids
                      only, and a made-up value would silently switch off a client's own checks.
                     utterance path verbose_json: {"task", "language" (japanese/english), "duration", "text", "ids"
                      (token ids incl. end of text), "segments": [one segment 0 .. duration: seek 0, temperature and
                      compression_ratio of the pass that produced the text (server.temp / cr), window 0], "server":
                      {timings in ms (recv, decode, queue, worker, handler) and the pipeline's metrics (feat_ms, enc_ms,
                      reload_ms, prefix_ms, loop_ms, wall_ms, tokens, cr, fallback, temp, early_stop, rewinds, guard,
                      guard_used, ...), "fe_frames", "vad" (see vad_filter)}}; srt / vtt: that one segment
                     utterance path, no speech: when the VAD (vad_filter) finds no speech region the answer is empty:
                      text "", ids [], segments [] (text format: an empty line; srt / vtt: no cues; json {"text": ""})
                     long path verbose_json: {"task", "language", "duration", "text", "segments": [{"id", "seek" (start
                      of the segment's window in 10-ms frames), "start", "end", "text", "tokens" (ids incl. timestamp
                      tokens), "temperature" (0.0: one greedy timestamp-mode pass per window), "compression_ratio" (of
                      the window's text, shared by its segments), "window"}], "server": {timing breakdown in s,
                      counts, "windows": [[start, end, next, stop, rule, tokens, timestamp tokens(, tag B/A | S sparse redo |
                      F gap fill: with recovery on)], ...], "ignored", "tidy" (see tidy), "stream": {"mode", "streamed" (the job ran while the
                      upload arrived), "restarted" (why a speculative job was replaced, or null), "started_at_s",
                      "upload_end_at_s", "verified_at_s", "first_window_before_upload_end_s", "vad_done_after_upload_end_s"}}};
                      times from the start of the request; "decode_s" runs from the helper job's start, so for a streamed
                      job it includes the upload; "starved_s" includes the time the card waited for the upload
    temperature      absent or 0; anything else -> 400
    prompt, timestamp_granularities[]=word, condition_on_previous_text=true -> 400 (not supported);
    timestamp_granularities[]=segment is accepted
    vad_filter       true (default) | false: long path without VAD (the seek rule over the whole file); utterance path:
                     the long path's VAD (same model, vad_threshold, vad_agc, span and merge rules) run by the prep
                     helper on the samples the card decoded may turn the answer into the empty answer; it only decides,
                     the card's input is not changed. When it is consulted depends on --utterance-vad:
                       phrase (default): only when the card's final text (after the guard) is a stock phrase
                         (sram_whisper.STOCK_PHRASES[language] after sram_whisper._norm_phrase), after the card is done;
                         empty answer when both agree (stock phrase and no speech region). Every other request does not
                         touch the helper.
                       all: on every request, in the helper while the card decodes; no speech region alone -> the empty
                         answer. Costs real speech: 11 of 3,500 held-out clips with speech came back empty (7 short
                         quiet en_ami words, 4 ja_reazon clips, one of them 6.7 s).
                       off: never.
                     server.vad = {"mode" (phrase | all | off), "filter" (the field), "consulted" (bool), "speech"
                     (true | false | null), and when consulted "regions", "speech_s", "max_prob", "ms" (helper wall),
                     "wait_ms" (after the card was done)}; consulted and speech null = no verdict (helper not available,
                     VAD error, or no verdict UTT_VAD_WAIT_S after the card: a safety net), with "reason": the card's
                     answer is returned (fail open) and counted. false: no VAD in any mode, as before.
    vad_threshold    Silero speech threshold, default 0.35 (0 < t < 1)
    vad_agc          true (default) | false: gain normalisation before the VAD
    vad_sequential   true: diagnostic - VAD as one sequential call after decoding (regions only at the end)
    gap_fill         long path: false | true | comma list of recovery parts (level, pre, phrase, fill, sparse; true = all);
                     default --gap-fill (on). false = method B exactly (longform.Seeker); otherwise longform.SeekerX
                     (docs/SERVER.md): one gain per VAD speech span for what the card hears, regions padded by
                     0.5 s before, stock-phrase windows dropped, thin segments and VAD speech without output decoded
                     again on their own. level / fill / sparse need the streaming VAD (vad_filter=true, not
                     vad_sequential; server.recover.not_applied lists the parts a request could not use); the
                     utterance path ignores the field
    tidy             long path: true (default) | false. true: text, segments, srt and vtt are made from the segments
                     after longform.tidy(): (1) each segment's start and end limited to its own window (a piece shorter
                     than 30 s can name a time after its end); (2) of two neighbouring segments from different windows
                     whose times overlap, one from a recovery piece (S / F), the recovery segment is dropped when its
                     whole normalised text (ja characters, en words) repeats the end of the segment before it (or the
                     start of the one after it): the same audio decoded twice; nothing else is removed and no text is
                     edited; (3) the segments in time order, the remaining overlaps trimmed (a segment starts where the
                     one before it ends, or the one before it ends where it starts). Decoding, windows (windows_detail)
                     and every token id are the same either way; false = the segments as decoded (responses before
                     this field, for comparisons). server.tidy = {"on"} plus, when on, the counts "clamped" (segments
                     changed by 1), "dropped" (2), "trimmed" (segments changed by 3; "split" / "point": the two rare
                     cases of 3 in longform.tidy, included in trimmed); the request log line (LONG ...) ends with
                     tidy=clamped/dropped/trimmed when one of them is non-zero. The utterance path ignores the field
    batch_size, beam_size   accepted and ignored (listed in server.ignored of verbose_json)
  GET /v1/models   {"object": "list", "data": [{"id": "whisper-large-v3-turbo", "object": "model", "created", "owned_by":
                    "local"}]};  GET /v1/models/whisper-large-v3-turbo: that object; another id -> 404
  GET /health      {"status": starting | ok | stopping | failed, "languages", "default_language", "language_detection"
                    (false), "in_flight"
                    (waiting + running + long jobs), "waiting", "running", "served", "errors" {status: count},
                    "uptime_s", "startup" {phase: s}, "long" {active, served, cancelled, failed (5xx), rejected (4xx), audio_s,
                    ts_rules (card | host), ts_undecided (timestamp-mode tokens the host decided)},
                    "prep" {state, pid, starts}, "stream" {mode, active, started, kept, restarted {reason: n},
                    not_started {reason: n}}, "utterance_vad" {mode, consulted, empty (empty answers), kept (speech
                    found: the card's answer), failed_open {helper | vad | timeout: n}, not_consulted (phrase: not a
                    stock phrase), not_requested (vad_filter=false)}}; HTTP 200 when ok, 503 otherwise. The request log
                    line of an utterance ends with vad=speech | EMPTY | failopen (consulted) | skip (not consulted) |
                    off (vad_filter=false or --utterance-vad off).
  Errors: {"error": {"message", "type", "param", "code"}} with status 400 / 401 / 404 / 405 / 413 / 415 / 500 / 503.
  The fallback's sampling seed is derived from the uploaded bytes (the batch tool seeds by file name).

Long path (longform.py, method "B"): the prep helper (prep_helper.py, its own Python environment
/opt/asr-prep, started by this server and kept warm) decodes the upload with PyAV to 16 kHz mono float32 into shared
memory (memfd), normalises the gain and runs Silero VAD while decoding goes on (its per-window front end in parallel
pieces, its LSTM once in order: the probabilities of one sequential call), and sends each speech region as soon as it
is final. Inside each region the device worker decodes 30 s windows in timestamp mode
(SramWhisper.encode + decode_timestamps; the timestamp rules run on the card, sram_whisper.py TS_RULES) and seeks
by openai-whisper's rule; segment times are the timestamp tokens plus the window offset. The card starts on the
first region while the VAD of later audio still runs.

Design: one worker thread owns the device - it opens it, builds the pipeline exactly as sram_whisper.py's __main__
does with its defaults (encoder fast12, lookahead 2, fallback, loop escape, guard phrase, fast features, encoder mode
trace, prompt trace, hot counts; ja = vocab/keep_ja_100.json, en = vocab/keep_en_script.json in one process), warms up
on synthetic audio and then runs one item at a time: an utterance request, or ONE window of a long job. Waiting
utterance requests go first, so a short request waits for at most one window; several long jobs take turns window by
window. A client that disconnects cancels its long job (no further windows). The asyncio loop only parses requests,
decodes short audio (thread pool, no ttnn) and waits. SIGTERM / SIGINT: no new requests (503), waiting utterance
requests and long jobs in progress get 503, the running item finishes, ttnn.close_mesh_device, the helper is ended,
exit 0. A pipeline exception answers 500 and stops the server (exit 1): the card state is then unknown. If the
helper dies, its jobs answer 500 and it is started again.

Upload streamed into processing (--stream-upload on): a file part that reaches STREAM_MIN bytes (an Ogg Opus file:
once its complete pages hold more than 31 s of audio) is written into a memfd as it arrives (no copy of the body in
this process). When the request so far (fields received before the file plus the server defaults) would go to the long
path and the file is a PCM WAV whose header gives more than 31 s or an Ogg Opus file whose pages so far hold more than
31 s (either: or mode=long), a speculative long job starts at once: the helper decodes the growing memfd (it blocks when it is ahead of
the upload; prep_helper.py "Growing input"), the VAD runs and the card decodes windows while the body is still
arriving. When the body is complete the request is checked exactly as without streaming; the speculative job is kept
only if that leads to the long path (short_s 0, not utterance-only) with the same language and parameters and the
helper confirms ("verified") that the complete file decodes exactly as streamed. Otherwise (a later form field, an
error, other routing, another format, a header the complete file contradicts, an error or a helper restart before
that point) the speculative job is cancelled and the request is processed from the complete upload as without
streaming: the response is the same either way, only the timing differs. Formats other than PCM WAV and Ogg Opus
are not streamed (FFmpeg asks for the file size when it opens a file); they only skip the copies. Ogg Opus is read by
FFmpeg as a stream; the helper accepts the result only if the complete file is a clean sequence of pages of one Opus
stream, the case in which FFmpeg's demuxer gives the same packets whether it can seek or not (decode_fast "Streaming").

Warm-up (no request pays compile or capture time): per language, one synthetic utterance per front-end length class
(FE_SHORT buckets 768 .. 2560 frames and the full 3000), twice; in between, per language one utterance through the
host-driven paths (first-token redo, timestamp-mode guard pass, a sampling pass). The first utterance captures the
encoder traces of every bucket; each language's first utterance captures its token traces and prompt trace.
--warmup-audio FILE adds that file (twice per language).
"""
import argparse, asyncio, collections, functools, hmac, io, itertools, json, mmap, os, queue, signal, sys, threading, time, zlib

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import soundfile as sf
import soxr
from aiohttp import web, BodyPartReader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import longform as LF
from prep_client import PrepClient, PrepError

LANGS = ("ja", "en")                           # construction order as `sram_whisper.py ja ... --lang2 en`
KEEP = {"ja": "keep_ja_100.json", "en": "keep_en_script.json"}
LANG_NAME = {"ja": "japanese", "en": "english"}
SR, MAX_S = 16000, 30.0
# file bytes before an upload goes to a memfd and a speculative long job may start. 4 MB arrive in 0.034 s at 1 GbE
# (0.34 s at 100 Mb/s), so starting there loses little; utterance uploads stay below it and keep the in-memory path
# (30 s of 16 kHz mono s16 WAV is 0.96 MB; larger 30-s WAVs, e.g. 5.8 MB at 48 kHz stereo, are kept from
# speculation by their header's duration under mode=auto)
STREAM_MIN = 4 << 20
STREAM_NOTIFY = 256 << 10     # tell the helper about new upload bytes at least every this many bytes
STREAM_NOTIFY_OGG = 32 << 10  # (Ogg Opus: 32 kB are about 8 s of audio at 32 kbit/s)
SPEC_MIN_S = MAX_S + 1.0      # mode=auto: speculate only on WAV headers that declare more audio than this
MODES = ("auto", "utterance", "long")
MODEL_ID = "whisper-large-v3-turbo"
# utterance VAD (--utterance-vad): how long the answer waits for the helper's verdict once the card is done. A safety
# net only (the helper needs about 4 - 17 ms for 2 - 30 s of audio); when it fires the card's answer is returned
# (fail open, counted in /health utterance_vad.failed_open.timeout)
UTT_VAD_WAIT_S = 5.0
IGNORED = ("batch_size", "beam_size")
FIELD_MAX = 65536             # bytes per form field (other than the file), checked while it is read
FIELDS_MAX = 64               # form fields (other than the file) per request


def log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()) + f" {msg}", flush=True)


def err(status, message, typ="invalid_request_error", param=None, headers=None):
    return web.json_response({"error": {"message": message, "type": typ, "param": param, "code": None}},
                             status=status, headers=headers)


class AudioError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class MemUpload:
    """an uploaded file in a memfd (written as it arrives; --stream-upload): used where the bytes were used"""

    def __init__(self, head):
        self.fd = os.memfd_create("asr-upload", os.MFD_CLOEXEC)
        self.n = 0
        try:
            self.write(head)
        except BaseException:
            self.close()                                 # (the caller never gets this object: nobody else closes it)
            raise

    def write(self, b):
        # explicit offsets: the helper's copy of the fd shares the file offset (it seeks)
        mv, off = memoryview(b), 0
        while off < len(mv):
            off += os.pwrite(self.fd, mv[off:], self.n + off)
        self.n += len(mv)

    def __len__(self):
        return self.n

    def head(self, n):
        return os.pread(self.fd, n, 0)

    def reader(self):
        # an open file description of its own (its own offset: the helper's jobs read the same memfd)
        return open(f"/proc/self/fd/{self.fd}", "rb")

    def key(self):
        if self.n == 0:
            return f"{zlib.crc32(b''):08x}0"
        with mmap.mmap(self.fd, self.n, prot=mmap.PROT_READ) as mm:
            return f"{zlib.crc32(mm):08x}{self.n:x}"

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def is_stock_phrase(text, lang):
    """--utterance-vad phrase: the pipeline's own stock-phrase test (the list and normalisation of the guard)"""
    import sram_whisper as SW                                 # (imported at start-up, before the signal handlers)
    return SW._norm_phrase(text) in SW.STOCK_PHRASES.get(lang, ())


def upload_key(data):
    """seeds the fallback's sampling, deterministic per upload"""
    return data.key() if isinstance(data, MemUpload) else f"{zlib.crc32(data):08x}{len(data):x}"


def wav_hint(head):
    """(byte rate, data offset, declared data size or None) of a RIFF/WAVE header, or None (a hint for starting a
    speculative job; the helper decides what it can stream)"""
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return None
    p, rate = 12, None
    while p + 8 <= len(head):
        tag, size = head[p:p + 4], int.from_bytes(head[p + 4:p + 8], "little")
        if tag == b"fmt " and p + 20 <= len(head):
            rate = int.from_bytes(head[p + 16:p + 20], "little")
        if tag == b"data":
            return (rate, p + 8, None if size in (0, 0xFFFFFFFF) else size) if rate else None
        p += 8 + size + (size & 1)
    return None


class OggHint:
    """the page headers of an Ogg upload as it arrives (a hint for starting a speculative job, as wav_hint; the helper
    checks every page): Opus pre-skip from the first page and the granule position of the last complete page.
    feed(read, n): read(off, k) -> bytes, n = bytes so far; only new pages are parsed."""

    def __init__(self):
        self.off, self.pre_skip, self.granule, self.bad = 0, None, -1, False

    def feed(self, read, n):
        while not self.bad:
            p = self.off
            if p + 27 > n:
                return
            h = read(p, 27)
            if h[:4] != b"OggS" or h[4] != 0:
                self.bad = True
                return
            ns = h[26]
            if p + 27 + ns > n:
                return
            size = 27 + ns + sum(read(p + 27, ns))
            if p + size > n:
                return
            if self.pre_skip is None:
                b = read(p + 27 + ns, 19)
                if not h[5] & 2 or len(b) < 19 or b[:8] != b"OpusHead":
                    self.bad = True
                    return
                self.pre_skip = int.from_bytes(b[10:12], "little")
            g = int.from_bytes(h[6:14], "little", signed=True)
            if g != -1:
                self.granule = g
            self.off = p + size

    def audio_s(self):
        """seconds of audio the pages so far declare (0 when none / not Ogg Opus)"""
        if self.bad or self.pre_skip is None or self.granule < 0:
            return 0.0
        return max(0, self.granule - self.pre_skip) / 48000


def decode_audio(data, min_s, max_s=MAX_S):
    """bytes | MemUpload -> (float32 mono 16 kHz samples, duration s, input rate, channels). Raises AudioError."""
    if not data:
        raise AudioError(400, "the uploaded file is empty")
    src = data.reader() if isinstance(data, MemUpload) else io.BytesIO(data)
    try:
        with sf.SoundFile(src) as f:
            sr, ch = f.samplerate, f.channels
            if sr < 1000:
                raise AudioError(400, f"unsupported sample rate {sr} Hz")
            # read at most a little over the limit (the frame count of some formats is only an estimate)
            x = f.read(frames=int(max_s * sr) + sr, dtype="float32", always_2d=True)
    except AudioError:
        raise
    except Exception as e:  # noqa  (libsndfile: unknown / damaged format)
        raise AudioError(415, "could not decode the audio file (accepted: what libsndfile reads, e.g. WAV, FLAC, OGG "
                              f"Vorbis / Opus, MP3): {str(e)[:120]}")
    finally:
        src.close()
    dur = len(x) / sr
    if dur > max_s:
        raise AudioError(413, f"audio longer than the limit of {max_s:.1f} s for the utterance path (mode=utterance)")
    if len(x) == 0:
        raise AudioError(400, "the audio has no samples")
    if dur < min_s:
        raise AudioError(400, f"audio too short ({dur:.3f} s; the minimum is {min_s:g} s)")
    if not np.isfinite(x).all():
        raise AudioError(400, "the audio contains non-finite samples")
    a = x[:, 0] if ch == 1 else x.mean(axis=1, dtype=np.float32)
    a = np.ascontiguousarray(a, dtype=np.float32)
    if sr != SR:
        a = np.ascontiguousarray(soxr.resample(a, sr, SR), dtype=np.float32)[:int(max_s * SR)]
    if len(a) and (a.max() > 1.0 or a.min() < -1.0):    # limited to full scale, as on the long path (prep_helper)
        a = np.clip(a, -1.0, 1.0)
    return a, dur, sr, ch


def synth(n, seed):
    """Deterministic speech-like test signal (harmonic tone with a moving pitch, syllable-rate envelope, a little
    noise): only used to drive the warm-up through every trace."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    f0 = 120 + 30 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6.3))
    ph = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(k * ph + rng.uniform(0, 6.3)) / k * (1.0 if 3 <= k <= 6 else 0.4) for k in range(1, 16))
    env = (0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t)) ** 2
    return (0.05 * x * env + 0.002 * rng.standard_normal(n)).astype(np.float32)


def parse_recover(v, default):
    """gap_fill form field (or the server default): None (method B) or SeekerX options"""
    v = (v if v not in (None, "") else default or "off").strip().lower()
    if v in ("false", "0", "no", "off", "none"):
        return None
    if v in ("true", "1", "yes", "on", "all"):
        return LF.recover_opts(LF.RECOVER_PARTS)
    return LF.recover_opts(p.strip() for p in v.split(",") if p.strip())


def _not_applied(lj):
    """recovery parts a long job asked for but could not use: level / fill / sparse need the VAD spans of the streaming
    VAD (vad_filter=false, vad_sequential: none; listed when any region came without them); pre needs VAD regions"""
    if not lj.recover:
        return []
    out = [p for p in ("level", "fill", "sparse") if p in lj.recover and lj.no_speech]
    if "pre" in lj.recover and not lj.vad:
        out.append("pre")
    return sorted(out)


def form_bool(v, name):
    v = (v or "").strip().lower()
    if v in ("true", "1", "yes", "on"):
        return True
    if v in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"{name} must be true or false, not {v[:20]!r}")


class Job:
    __slots__ = ("audio", "lang", "key", "fut", "loop", "t_enq")

    def __init__(self, audio, lang, key, fut, loop):
        self.audio, self.lang, self.key, self.fut, self.loop = audio, lang, key, fut, loop
        self.t_enq = time.perf_counter()


class Cancelled(Exception):
    pass


class _Req:
    """a request's upload streaming state"""

    def __init__(self):
        self.t0m = None
        self.up = None                                       # MemUpload
        self.spec = None                                     # its speculative LongJob (not yet kept)
        self.spec_done = False                               # decided whether to start one
        self.fed = 0                                         # upload bytes announced to the helper
        self.ogg = None                                      # OggHint of an upload that starts with an Ogg page
        self.why = "other"                                   # why the speculative job is dropped if the request ends
        self.restart = None                                  # why it was dropped


class SpecRestart(Exception):
    """a speculative job cannot be kept: the request is processed from the complete upload"""


def _quiet(fut):
    if not fut.cancelled():
        fut.exception()


class PcmMap:
    """Read-only view of the helper's PCM memfd (float32 16 kHz mono; it grows while the helper decodes). valid: the
    samples [0, valid) the helper has announced as written (regions, "short", "decoded"); a window beyond them is
    refused (ValueError), never answered with a shorter array or with samples that were not written."""

    def __init__(self, fd):
        self.fd, self.mm, self.a = fd, None, None
        self.valid = 0
        self.lock = threading.Lock()                     # close() may run in two threads (a job released twice)

    def set_valid(self, n):
        self.valid = max(self.valid, int(n))

    def window(self, a, b):
        if not 0 <= a <= b <= self.valid:
            raise ValueError(f"PCM window [{a}, {b}) outside the valid samples [0, {self.valid})")
        if self.a is None or len(self.a) < b:
            size = os.fstat(self.fd).st_size
            self.mm = mmap.mmap(self.fd, size, prot=mmap.PROT_READ)
            self.a = np.frombuffer(self.mm, np.float32)
            if len(self.a) < b:
                raise ValueError(f"PCM window [{a}, {b}) beyond the PCM file ({len(self.a)} samples)")
        return np.array(self.a[a:b])

    def close(self):
        with self.lock:
            self.a = self.mm = None
            fd, self.fd = self.fd, None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def close_later(self):
        """close() in a thread: the last reference to a large memfd frees its pages then (2026-12-15: 34 ms for 74 min
        of audio), which must not hold up the response on the event loop"""
        threading.Thread(target=self.close, daemon=True, name="pcm-close").start()


class LongJob:
    """One long-path request: helper events in, windows out (state changes under Sched.cv)."""
    ids = itertools.count(1)

    def __init__(self, srv, lang, vad, loop, t0, params, recover=None):
        self.srv, self.lang, self.vad, self.loop, self.params = srv, lang, vad, loop, params
        self.recover = recover                               # None = method B (Seeker); else SeekerX options
        self.no_speech = 0                                   # regions that came without the VAD spans
        self.id = f"j{next(LongJob.ids)}"
        self.t0 = t0                                         # time.monotonic() at the request's start
        self.route = loop.create_future()                    # ("short", n) | ("long",) | AudioError
        self.fut = loop.create_future()                      # final: None (segments in seeker) | exception
        self.seeker = None
        self.pcm, self.n, self.info = None, None, {}
        self.cancelled = self.finished = self.registered = False
        self.error = None
        self.t = {}                                          # event times (monotonic)
        self.vad_stats = {}
        self.card = collections.Counter()
        self.starved = self.wait_others = 0.0
        self.t_added = None
        self.n_regions = 0
        self.early = []                                      # regions that arrived before the seeker exists
        self.closed = False                                  # the helper's VAD is done
        self.spec = self.adopted = False                     # speculative (upload still arriving) / kept by the request
        self.spec_reason = None                              # why the helper ended a speculative job
        self.restarted = None                                # (a job that replaced a speculative one: why)
        self.pcm_closed = False
        self.released = False                                # release() has run (it may be called twice)
        self.fut.add_done_callback(_quiet)
        self.route.add_done_callback(_quiet)

    # ---- helper events (reader thread) --------------------------------------------------------------------------
    def on_event(self, ev, fd):
        try:
            self._on_event(ev, fd)
        except Exception as e:  # noqa  (host error while handling the event: this job fails, the server goes on)
            with self.srv.worker.sched.cv:
                self.srv.worker.sched.job_error(self, e, f"helper event {ev.get('ev')!r}")

    def _valid(self, n):
        if self.pcm is not None:
            self.pcm.set_valid(n)

    def _on_event(self, ev, fd):
        k, sched = ev["ev"], self.srv.worker.sched
        now = time.monotonic()
        if k == "pcm":
            with sched.cv:                                   # (release() reads pcm_closed / pcm under the same lock)
                late = self.pcm_closed
                if not late:
                    self.pcm = PcmMap(fd)
            if late:                                         # the request has ended already
                os.close(fd)
                return
            self.info = dict(input_rate=ev.get("in_rate"), input_channels=ev.get("in_channels"), codec=ev.get("codec"))
            self.t["pcm"] = now
        elif k == "short":
            self.n, self.t["decoded"] = ev["n"], now
            self._valid(ev["n"])
            self.decode_s = ev["decode_s"]
            self.loop.call_soon_threadsafe(_resolve, self.route, ("short", ev["n"]), None)
        elif k == "long":
            self.t["long"] = now
            self.loop.call_soon_threadsafe(_resolve, self.route, ("long",), None)
        elif k == "region":
            with sched.cv:
                self._valid(ev["hi"])
                sp = ev.get("speech")
                self.no_speech += sp is None
                if self.seeker is not None:
                    self.seeker.add_region(ev["lo"], ev["hi"], *([sp] if self.recover else []))
                else:
                    self.early.append((ev["lo"], ev["hi"], sp))
                self.t.setdefault("first_region", ev["t"])
                self.t["last_region"] = ev["t"]
                self.n_regions += 1
                sched.cv.notify_all()
        elif k == "decoded":
            self.n, self.t["decoded"], self.decode_s = ev["n"], ev["t"], ev["decode_s"]
            self._valid(ev["n"])
            self.info["clipped"] = ev.get("clipped")
        elif k == "done":
            with sched.cv:
                self.vad_stats = {x: ev.get(x) for x in ("check", "agc_cpu_s", "vad_cpu_s", "rnn_cpu_s", "scan_cpu_s",
                                                         "check_cpu_s", "pieces", "n_sent_streaming", "vad_wall_s",
                                                         "probs_exact", "verify_regions")}
                self.t["vad_done"] = ev.get("t_done", now)
                self.closed = True
                if self.seeker is not None:
                    self.seeker.close()
                self.finish_if_done()
                sched.cv.notify_all()
        elif k == "verified":
            self.t["verified"] = ev.get("t", now)
        elif k in ("error", "spec_fail"):
            e = AudioError(int(ev.get("status", 500)), ev.get("message", "prep helper error"))
            with sched.cv:
                if k == "spec_fail" or (self.spec and not self.adopted):
                    # not this request's answer: the complete upload is processed again
                    self.spec_reason = ev.get("reason") if k == "spec_fail" else f"helper error {e.status}"
                    e = SpecRestart(self.spec_reason)
                self.error = e
                self.finish_if_done()
                sched.cv.notify_all()
            self.loop.call_soon_threadsafe(_resolve, self.route, None, e)

    def start_windows(self, worker):
        """switch from routing to decoding: the seeker gets the regions that arrived so far (under Sched.cv)."""
        w = worker.w
        self.ts_window = functools.partial(worker.ts_window, self.lang)
        dec = lambda ids: w.proc.decode(ids, skip_special_tokens=True)
        if self.recover:
            import sram_whisper as SW
            phrases = SW.STOCK_PHRASES.get(self.lang, ())
            sk = LF.SeekerX(w.nots + 1, w.eos, dec, tag="B" if self.vad else "A", opts=self.recover, lang=self.lang,
                            is_stock=lambda t: SW._norm_phrase(t) in phrases, pcm=self.pcm.window)
        else:
            sk = LF.Seeker(w.nots + 1, w.eos, dec, tag="B" if self.vad else "A")
        for lo, hi, sp in self.early:
            sk.add_region(lo, hi, *([sp] if self.recover else []))
        if self.closed:
            sk.close()
        self.seeker = sk

    # ---- (under Sched.cv) ----------------------------------------------------------------------------------------
    def finish_if_done(self):
        if self.finished or not self.registered:
            if not self.registered and (self.error is not None or self.cancelled) and not self.finished:
                self.finished = True
                self._resolve()
            return
        if self.seeker is not None and self.seeker.pending is not None:
            return                                           # a window is on the card: finish after it
        if self.error is not None or self.cancelled or (self.seeker is not None and self.seeker.done()):
            self.finished = True
            self.t["finished"] = time.monotonic()
            self.srv.worker.sched.drop(self)
            self._resolve()

    def _resolve(self):
        exc = self.error if self.error is not None else (Cancelled() if self.cancelled else None)
        self.loop.call_soon_threadsafe(_resolve, self.fut, None, exc)

    def release(self):
        """(loop) the request is done with this job: cancel it if it still runs; the PCM map is closed once no window
        of it is on the card"""
        sched = self.srv.worker.sched
        with sched.cv:
            if not self.finished:
                self.cancelled = True
                self.finish_if_done()
                sched.cv.notify_all()
            self.pcm_closed = True
            first, self.released = not self.released, True
            busy = self.seeker is not None and self.seeker.pending is not None
            pcm = self.pcm                                   # (set under this lock, or never once pcm_closed is set)
        _resolve(self.route, None, Cancelled())
        if not first or pcm is None:                         # (closed by the first call, or never handed over)
            return
        if busy:
            self.fut.add_done_callback(lambda _: pcm.close_later())
        else:
            pcm.close_later()


class Sched:
    """The device worker's queue: utterance requests (FIFO, first) and long jobs (one window each, in turn)."""

    def __init__(self):
        self.cv = threading.Condition()
        self.utt = collections.deque()
        self.longs = []
        self.rr = 0

    # utterance queue (the interface of queue.Queue that the server uses)
    def qsize(self):
        return len(self.utt)

    def put(self, job):
        with self.cv:
            self.utt.append(job)
            self.cv.notify_all()

    def get_nowait(self):
        with self.cv:
            if not self.utt:
                raise queue.Empty
            return self.utt.popleft()

    def add_long(self, lj):
        with self.cv:
            lj.registered = True
            lj.t_added = time.monotonic()
            if not lj.finished:
                self.longs.append(lj)
                try:
                    lj.finish_if_done()
                except Exception as e:  # noqa  (it may run the seek / recovery logic)
                    self.job_error(lj, e, "add")
            self.cv.notify_all()

    def drop(self, lj):                                       # (under cv)
        if lj in self.longs:
            self.longs.remove(lj)

    def job_error(self, lj, e, where, clear_pending=False):
        """(under cv; called in an except block) an exception in host work that belongs to one long job (its window's
        samples, the seek / recovery logic, a helper event): that job fails (HTTP 500), the server goes on.
        clear_pending: (device worker) the job's window is not on the card any more."""
        import traceback
        traceback.print_exc()
        log(f"ERR long job {lj.id} ({where}): {type(e).__name__}: {str(e)[:300]}; the job fails, the server goes on")
        if clear_pending and lj.seeker is not None:
            lj.seeker.pending = None
        if lj.error is None:
            lj.error = AudioError(500, f"server error in the long path ({type(e).__name__})")
        # (before the helper routed the job, the request waits on the route: it gets the error there)
        lj.loop.call_soon_threadsafe(_resolve, lj.route, None, lj.error)
        try:
            lj.finish_if_done()
        except Exception:  # noqa  (finish_if_done only reads the seeker when the job has no error: not reached)
            if not lj.finished:
                lj.finished = True
                self.drop(lj)
                lj._resolve()
        self.cv.notify_all()

    def _ready(self, lj):
        """lj.ready() (it runs the seek / recovery logic); an exception fails that job only"""
        try:
            return lj.ready()
        except Exception as e:  # noqa
            self.job_error(lj, e, "ready", clear_pending=True)
            return False

    def next(self):
        """("utt", job) | ("long", lj, (seek, end), others_ready) | None (stop). Blocks."""
        with self.cv:
            t_idle = None
            while True:
                if self.utt:
                    item = self.utt.popleft()
                    res = None if item is None else ("utt", item, [lj for lj in list(self.longs) if self._ready(lj)])
                    break
                res = None
                n = len(self.longs)
                cands = self.longs[self.rr % n:] + self.longs[:self.rr % n] if n else []
                for lj in cands:                              # (finish_if_done may remove a job from self.longs)
                    if lj.finished or lj.cancelled or lj.error is not None or lj.seeker is None:
                        continue
                    try:
                        w = lj.seeker.next_window()
                        if w is None:
                            lj.finish_if_done()
                            continue
                    except Exception as e:  # noqa
                        self.job_error(lj, e, "next window", clear_pending=True)
                        continue
                    self.rr = self.longs.index(lj) + 1
                    res = ("long", lj, w, [o for o in list(self.longs) if o is not lj and self._ready(o)])
                    break
                if res is not None:
                    break
                if t_idle is None:
                    t_idle = time.monotonic()
                self.cv.wait()
            if t_idle is not None:
                now = time.monotonic()
                for lj in self.longs:
                    lj.starved += now - max(t_idle, lj.t_added)
            return res


def _ready(lj):
    return (not lj.finished and not lj.cancelled and lj.error is None and lj.seeker is not None
            and lj.seeker.ready())


LongJob.ready = _ready


class Worker(threading.Thread):
    """Owns the device: every ttnn call of this process happens in run()."""

    def __init__(self, srv, args):
        super().__init__(name="device-worker", daemon=False)
        self.srv, self.args = srv, args
        self.sched = Sched()
        self.q = self.sched                                   # (utterance queue interface)
        self.running = 0
        self.stop_flag = False
        self.startup = {}
        self.w = self.dev = None
        self.last_ts = {}

    def run(self):
        import ttnn
        ok = False
        try:
            self._build(ttnn)
            self._warmup()
            ok = not self.stop_flag
        except Exception as e:  # noqa
            import traceback
            traceback.print_exc()
            log(f"ERR start-up failed: {type(e).__name__}: {str(e)[:500]}")
            self.srv.from_worker(self.srv.failed, 1)
        try:
            if ok:
                self.srv.from_worker(self.srv.ready)
                try:
                    self._serve()
                except BaseException as e:  # noqa  (anything unexpected in the loop itself: the server stops, exit 1)
                    try:
                        self._drop_pending()
                    finally:
                        self._fatal(e, None, None)
        finally:                                          # (also when _fatal itself fails)
            if self.dev is not None:
                t = time.perf_counter()
                try:
                    ttnn.close_mesh_device(self.dev)
                    log(f"INFO device closed ({time.perf_counter() - t:.2f} s)")
                except Exception as e:  # noqa
                    log(f"ERR close_mesh_device: {e}")
                    self.srv.exit_code = 1
            self.srv.from_worker(self.srv.worker_done)

    def _drop_pending(self):
        """(the loop failed) no window is on the card any more: a job waiting for one can be finished (the shutdown
        sets its error; one that has an error already is finished here)"""
        with self.sched.cv:
            for lj in list(self.sched.longs):
                if lj.seeker is not None:
                    lj.seeker.pending = None
                if lj.error is not None and not lj.finished:
                    try:
                        lj.finish_if_done()
                    except Exception:  # noqa
                        pass
            self.sched.cv.notify_all()

    def _build(self, ttnn):
        import sram_whisper as SW
        t0 = time.perf_counter()
        # as sram_whisper.py __main__ (FE_SHORT=1 with --enc-mode trace: l1_small 8192; FE_L1S overrides)
        l1s = int(os.environ.get("FE_L1S", "0")) or (SW.F.WHISPER_L1_SMALL_SIZE if os.environ.get("FE_SHORT", "1") == "0" else 8192)
        self.dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=l1s, trace_region_size=SW.F.WHISPER_TRACE_REGION_SIZE)
        t1 = time.perf_counter()
        import enc_variants
        enc_variants.install("fast12")
        vocab = os.path.join(HERE, "vocab")
        keeps = {l: json.load(open(os.path.join(vocab, KEEP[l]))) for l in LANGS}
        counts = {l: np.load(c) for l in LANGS for c in [os.path.join(vocab, f"counts_{l}.npy")] if os.path.exists(c)}
        w = SW.SramWhisper(self.dev, LANGS[0], keeps[LANGS[0]], {}, suppress="hf", lookahead=2, host_encoder=False,
                           fallback=True, retry_stop=True, loop_escape=True, logits_dram=True,
                           more={l: keeps[l] for l in LANGS[1:]}, hot_counts=counts, prompt_trace=True)
        w.drain = False
        w.guard = "phrase"
        from feat_fast import FastLogMel
        w.feat_fast = FastLogMel(w.proc.feature_extractor, threads=0)
        from enc_pipe import EncPipe
        w.enc_pipe = EncPipe(w)
        self.w = w
        t2 = time.perf_counter()
        self.startup.update(open_device_s=round(t1 - t0, 2), build_s=round(t2 - t1, 2))
        log(f"INFO device opened in {t1 - t0:.1f} s, pipeline built in {t2 - t1:.1f} s")

    def _classes(self):
        """(front-end length m, samples): the longest clip (<= 30 s) per front-end length class."""
        ff, ep = self.w.feat_fast, self.w.enc_pipe
        best = {}
        for n in range(1600, int(MAX_S * SR) + 1, 160):
            fn = ff.frames_needed(n)
            m = (ep.fe_short.pick(ep.buckets, fn) or 3000) if ep.short else 3000
            best[m] = n
        return sorted(best.items())

    def _warmup(self):
        w, t0 = self.w, time.perf_counter()
        classes = self._classes()
        n = 0

        def run(audio, key, lang, **kw):
            nonlocal n
            if self.stop_flag:
                raise StopIteration
            t = time.perf_counter()
            w.transcribe(audio, key, language=lang, **kw)
            n += 1
            return (time.perf_counter() - t) * 1e3
        try:
            first = {}
            for lang in LANGS:                               # round 1: captures (encoder traces, each language's traces)
                for m, L in classes:
                    first[(lang, m)] = run(synth(L, m), f"warmup:{m}", lang)
            for lang in LANGS:                               # host-driven paths: first-token redo, guard pass, sampling
                old = w.guard
                w.guard = "always"
                os.environ["REDO_ALWAYS"] = "1"
                try:
                    run(synth(classes[len(classes) // 2][1], 7), "warmup:paths", lang, debug_temp=0.4)
                finally:
                    w.guard = old
                    os.environ.pop("REDO_ALWAYS", None)
            last = {}
            for lang in LANGS:                               # round 2: every trace replayed once more
                for m, L in classes:
                    last[(lang, m)] = run(synth(L, m), f"warmup:{m}", lang)
            if self.args.warmup_audio:
                a, dur, _, _ = decode_audio(open(self.args.warmup_audio, "rb").read(), 0.0)
                for lang in LANGS:
                    for _ in range(2):
                        run(a, "warmup:file", lang)
        except StopIteration:
            log("INFO warm-up interrupted by a stop request")
            return
        dt = time.perf_counter() - t0
        self.startup["warmup_s"] = round(dt, 2)
        log(f"INFO warm-up: {n} utterances in {dt:.1f} s; round 1 (captures) / round 2 ms per class: " +
            "; ".join(f"{l} {m}: {first[(l, m)]:.0f}/{last[(l, m)]:.0f}" for l in LANGS for m, _ in classes))

    def ts_window(self, lang, audio):
        """The long path's card call (the seam of longform.py): encode, then the timestamp-mode pass right after it
        (no fast pass). Returns (ids incl. timestamps and end of text, stop); timings in self.last_ts."""
        w = self.w
        w._select(lang)
        m = w.encode(audio)
        _, ids, ms, stop = w.decode_timestamps()
        self.last_ts = dict(feat_ms=m["feat_ms"], enc_ms=m["enc_ms"] + m["reload_ms"], ts_ms=ms,
                            fe_frames=int(getattr(w.enc_pipe, "next_m", 0)))
        return ids, stop

    def _serve(self):
        while True:
            item = self.sched.next()
            if item is None:
                return
            t1 = time.perf_counter()
            if item[0] == "utt":
                job = item[1]
                if job.fut.cancelled():
                    continue
                self.running = 1
                try:
                    text, ids, m = self.w.transcribe(job.audio, job.key, language=job.lang)
                    m["fe_frames"] = int(getattr(self.w.enc_pipe, "next_m", 0))
                    res = (text, ids, m, (t1 - job.t_enq) * 1e3, (time.perf_counter() - t1) * 1e3)
                    job.loop.call_soon_threadsafe(_resolve, job.fut, res, None)
                except Exception as e:  # noqa
                    self._fatal(e, job.loop, job.fut)
                    return
                self.running = 0
            else:
                _, lj, (seek, end), _ = item
                self.running = 1
                try:                                         # host work of this job (no card call): fails the job only
                    audio = lj.pcm.window(seek, end)
                    if lj.recover:
                        audio = lj.seeker.condition(seek, end, audio)
                except Exception as e:  # noqa
                    with self.sched.cv:
                        self.sched.job_error(lj, e, "window samples", clear_pending=True)
                    audio = None
                if audio is not None:
                    try:
                        lj.t.setdefault("first_window", time.monotonic())
                        ids, stop = lj.ts_window(audio)
                        tm = dict(self.last_ts, wall_ms=(time.perf_counter() - t1) * 1e3)
                    except Exception as e:  # noqa  (the card's state is unknown: the server stops)
                        with self.sched.cv:
                            lj.seeker.pending = None
                            lj.error = e
                            lj.finish_if_done()
                        self._fatal(e, None, None)
                        return
                    with self.sched.cv:
                        try:
                            lj.seeker.feed(ids, stop, tm)
                            for k in ("feat_ms", "enc_ms", "ts_ms", "wall_ms"):
                                lj.card[k] += tm[k]
                            lj.card["tokens"] += len(ids)
                            lj.t["last_window"] = time.monotonic()
                            lj.finish_if_done()
                        except Exception as e:  # noqa  (post-processing of this job's window)
                            self.sched.job_error(lj, e, "window result", clear_pending=True)
                self.running = 0
            dt = time.perf_counter() - t1
            with self.sched.cv:
                for o in item[-1]:
                    o.wait_others += dt

    def _fatal(self, e, loop, fut):
        """the card's state is unknown, or the loop itself failed: no new requests from now on (/health 503), every
        waiting request gets an answer (the loop's shutdown), the device is closed (run()), exit status 1"""
        try:
            import traceback
            traceback.print_exc()
            log(f"ERR pipeline: {type(e).__name__}: {str(e)[:500]}; stopping the server")
        finally:                                          # (the stop itself never depends on the logging)
            self.srv.state = "stopping"
            self.stop_flag = True
            self.srv.exit_code = 1
            self.running = 0
            try:
                if fut is not None:
                    loop.call_soon_threadsafe(_resolve, fut, None, e)
            finally:
                self.srv.from_worker(self.srv.fatal_stop, "pipeline error")


def _resolve(fut, res, exc):
    if fut.done():
        return
    if exc is not None:
        fut.set_exception(exc)
    else:
        fut.set_result(res)


class Server:
    def __init__(self, args):
        self.args = args
        self.state = "starting"
        self.exit_code = 0
        self.t_start = time.time()
        self.t0 = time.perf_counter()
        self.served = 0
        self.errors = collections.Counter()
        self.long = collections.Counter()
        self.long_jobs = set()
        self.key = os.environ.get("ASR_API_KEY") or None
        self.limit = int(args.max_upload_mb * 1024 * 1024)
        self.loop = None
        self.stop_event = None
        self.worker = Worker(self, args)
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="audio-decode")
        self.prep = None
        self.prep_state = "off"
        self.prep_starts = []
        self.stream = collections.Counter()                 # speculative jobs: started, kept
        self.stream_restarted = collections.Counter()       # reason -> speculative jobs cancelled
        self.stream_skipped = collections.Counter()         # reason -> large uploads without a speculative job
        self.uvad = collections.Counter()                   # utterance VAD: consulted, kept, empty, skip, off (vad_filter=false)
        self.uvad_failed = collections.Counter()            # reason -> answers returned without a verdict (fail open)
        self.uvad_ids = itertools.count(1)

    # ---- the prep helper ----
    def start_prep(self):
        """(thread) start the helper; on exit it is started again unless the server stops."""
        a = self.args
        py, script = a.prep_python, os.path.join(HERE, "prep_helper.py")
        if not os.path.exists(py):
            self.prep_state = "missing"
            log(f"WARN no prep environment ({py}): long audio and formats libsndfile cannot read are refused "
                "(create it with tools/make_prep_env.sh)")
            return
        self.prep_state = "starting"
        c = PrepClient(py, script, ["--vad-threads", str(a.vad_threads), "--opus-workers", str(a.opus_workers)],
                       log=log, on_exit=self._prep_exit)
        try:
            info = c.start()
        except Exception as e:  # noqa
            self.prep_state = "down"
            log(f"ERR prep helper: {e}")
            return
        self.prep, self.prep_state = c, "ok"
        self.prep_starts.append(time.time())
        log(f"INFO prep helper ready: {info}")

    def _prep_exit(self, rc):
        if self.state in ("stopping", "failed"):
            return
        self.prep_state = "down"
        log(f"ERR prep helper exited (status {rc}); starting it again")
        recent = [t for t in self.prep_starts if time.time() - t < 60]
        if len(recent) >= 5:
            log("ERR prep helper: 5 starts within a minute; not starting it again")
            return
        threading.Timer(1.0, self.start_prep).start()

    # ---- called from the worker through the loop ----
    def from_worker(self, fn, *a):
        if self.loop is not None:
            self.loop.call_soon_threadsafe(fn, *a)

    def ready(self):
        if self.state == "starting":
            self.state = "ok"
            self.worker.startup["total_s"] = round(time.perf_counter() - self.t0, 2)
            log(f"INFO ready: languages {','.join(LANGS)} (default {self.args.language}), start-up {self.worker.startup}, "
                f"prep helper {self.prep_state}")

    def failed(self, code):
        self.state, self.exit_code = "failed", code
        self.stop_event.set()

    def request_stop(self, why):
        if self.state in ("stopping",):
            log(f"INFO {why}: already stopping")
            return
        log(f"INFO {why}: stopping (running item finishes, waiting requests and long jobs get 503)")
        self.state = "stopping"
        self.worker.stop_flag = True
        self.stop_event.set()

    def fatal_stop(self, why):
        """(loop) the device worker has stopped on an error: shut down as on SIGTERM (state may already be stopping)"""
        log(f"INFO {why}: stopping (waiting requests and long jobs get 503)")
        self.state = "stopping"
        self.worker.stop_flag = True
        self.stop_event.set()

    def worker_done(self):
        pass

    # ---- HTTP ----
    def _log_req(self, lang, audio_s, status, t0, queue_ms=None, extra=""):
        ms = (time.perf_counter() - t0) * 1e3
        q = f"{queue_ms:.1f}" if queue_ms is not None else "-"
        a = f"{audio_s:.2f}" if audio_s is not None else "-"
        log(f"REQ lang={lang or '-'} audio_s={a} status={status} server_ms={ms:.1f} queue_ms={q}{extra}")

    def _fail(self, t0, status, msg, lang=None, audio_s=None, typ="invalid_request_error", param=None, headers=None):
        self.errors[str(status)] += 1
        self._log_req(lang, audio_s, status, t0)
        return err(status, msg, typ, param, headers)

    async def health(self, request):
        w = self.worker
        waiting = w.q.qsize()
        la = self._active_long()
        body = dict(status=self.state, languages=list(LANGS), default_language=self.args.language, language_detection=False,
                    in_flight=waiting + w.running + la, waiting=waiting, running=w.running, served=self.served,
                    errors=dict(self.errors), uptime_s=round(time.time() - self.t_start, 1), startup=w.startup,
                    model=MODEL_ID, default_mode=self.args.default_mode,
                    long=dict(active=la, served=self.long["served"], cancelled=self.long["cancelled"],
                              failed=self.long["failed"], rejected=self.long["rejected"],
                              audio_s=round(self.long["audio_s"], 1),
                              ts_rules=getattr(w.w, "ts_mode", None), ts_undecided=getattr(w.w, "ts_undecided", 0)),
                    prep=dict(state=self.prep_state, pid=self.prep.proc.pid if self.prep and self.prep.alive else None,
                              starts=len(self.prep_starts)),
                    stream=dict(mode=self.args.stream_upload,
                                active=sum(1 for j in self.long_jobs if j.spec and not j.adopted and not j.finished),
                                started=self.stream["started"], kept=self.stream["kept"],
                                restarted=dict(self.stream_restarted), not_started=dict(self.stream_skipped)),
                    utterance_vad=dict(mode=self.args.utterance_vad, consulted=self.uvad["consulted"],
                                       empty=self.uvad["empty"], kept=self.uvad["kept"], failed_open=dict(self.uvad_failed),
                                       not_consulted=self.uvad["skip"], not_requested=self.uvad["off"]))
        return web.json_response(body, status=200 if self.state == "ok" else 503)

    async def models(self, request):
        """GET /v1/models[/{model}] (OpenAI's model list / model object; same key rule as /v1/audio/transcriptions)"""
        obj = dict(id=MODEL_ID, object="model", created=int(self.t_start), owned_by="local")
        mid = request.match_info.get("model")
        if mid is None:
            return web.json_response(dict(object="list", data=[obj]))
        if mid != MODEL_ID:
            return self._fail(time.perf_counter(), 404, f"model {mid[:60]!r} not found (available: {MODEL_ID})",
                              param="model")
        return web.json_response(obj)

    @web.middleware
    async def middleware(self, request, handler):
        if request.path.startswith("/v1/") and self.key is not None:
            got = request.headers.get("Authorization", "")
            if not hmac.compare_digest(got.encode("utf-8", "replace"), ("Bearer " + self.key).encode("utf-8")):
                return self._fail(time.perf_counter(), 401, "missing or invalid API key (Authorization: Bearer <key>)",
                                  typ="authentication_error", headers={"WWW-Authenticate": "Bearer"})
        try:
            return await handler(request)
        except web.HTTPException as e:
            if e.status < 400:
                raise
            self.errors[str(e.status)] += 1
            return err(e.status, e.reason, "invalid_request_error" if e.status < 500 else "server_error")

    def _active_long(self):
        """long jobs in progress as /health shows them (speculative jobs not yet kept by their request: no)"""
        return sum(1 for j in self.long_jobs if not j.finished and not (j.spec and not j.adopted))

    def _busy_long(self, own=None):
        """long jobs as --max-long-jobs counts them, the same for starting a speculative job and for admitting a
        request: every unfinished job (speculative or not), except the request's own speculative job (own: it becomes
        the request's job)"""
        return sum(1 for j in self.long_jobs if not j.finished and j is not own)

    async def transcriptions(self, request):
        ctx = _Req()
        try:
            return await self._transcriptions(request, ctx)
        finally:
            if ctx.spec is not None:
                self._spec_drop(ctx, ctx.why)
            if ctx.up is not None:
                ctx.up.close()

    async def _transcriptions(self, request, ctx):
        t0 = time.perf_counter()
        t0m = ctx.t0m = time.monotonic()
        a = self.args
        if self.state != "ok":
            return self._fail(t0, 503, f"server {self.state}", typ="service_unavailable")
        if not request.content_type.startswith("multipart/form-data"):
            return self._fail(t0, 400, "expected multipart/form-data")
        if request.content_length is not None and request.content_length > self.limit + 65536:
            return self._fail(t0, 413, f"upload larger than the limit of {a.max_upload_mb:g} MB")
        fields, data, fname = {}, None, None
        n_fields = 0
        stream = a.stream_upload == "on"
        ctx.why = "upload"
        try:
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if not isinstance(part, BodyPartReader):
                    return self._fail(t0, 400, "nested multipart is not supported")
                if part.name == "file":
                    if data is not None:
                        return self._fail(t0, 400, "more than one file", param="file")
                    buf, up = bytearray(), None
                    while True:
                        chunk = await part.read_chunk(1 << 20)
                        if not chunk:
                            break
                        if up is None:
                            buf += chunk
                            n = len(buf)
                        else:
                            up.write(chunk)
                            n = up.n
                        if n > self.limit:
                            return self._fail(t0, 413, f"upload larger than the limit of {a.max_upload_mb:g} MB", param="file")
                        if stream and up is None and (n >= STREAM_MIN or self._ogg_early(ctx, buf)):
                            try:
                                up = ctx.up = MemUpload(buf)
                                buf = None
                            except OSError as e:                # (no memfd: this upload stays in memory)
                                log(f"WARN upload memfd: {e}")
                                stream = False
                        if up is not None:
                            self._spec_progress(ctx, fields, up)
                    if up is None:
                        data = bytes(buf)
                    else:
                        data = up
                        if ctx.spec is not None:
                            self.prep.feed(ctx.spec.id, up.n, end=True)
                    fname = part.filename
                else:
                    # bounded while it is read (count, bytes); then decoded as part.read(decode=True) did (aiohttp
                    # applies Content-Transfer-Encoding only: a form-data part's Content-Encoding is not expanded)
                    n_fields += 1
                    if n_fields > FIELDS_MAX:
                        return self._fail(t0, 400, f"more than {FIELDS_MAX} form fields")
                    raw = bytearray()
                    while True:
                        chunk = await part.read_chunk(8192)
                        if not chunk:
                            break
                        raw += chunk
                        if len(raw) > FIELD_MAX:
                            return self._fail(t0, 400, f"form field {part.name!r} too large", param=part.name)
                    v = part.decode(bytes(raw))
                    if len(v) > FIELD_MAX:
                        return self._fail(t0, 400, f"form field {part.name!r} too large", param=part.name)
                    fields.setdefault(part.name, []).append(bytes(v).decode("utf-8", "replace").strip())
        except Exception as e:  # noqa  (client went away mid-upload, malformed body)
            return self._fail(t0, 400, f"could not read the request body ({type(e).__name__})")
        ctx.why = "request"
        t_body = time.perf_counter()
        get = lambda k: (fields.get(k) or [None])[-1]
        fmt = get("response_format") or "json"
        if fmt not in ("json", "text", "verbose_json", "srt", "vtt"):
            return self._fail(t0, 400, f"unknown response_format {fmt!r} (json, text, verbose_json, srt, vtt)", param="response_format")
        for k in ("timestamp_granularities[]", "timestamp_granularities"):
            bad = [v for v in fields.get(k) or [] if v and v != "segment"]
            if bad:
                return self._fail(t0, 400, f"timestamp_granularities {bad[0][:20]!r} is not supported (word timestamps are "
                                           "not available; segment times are in verbose_json)", param=k)
        if any(fields.get("prompt") or []):
            return self._fail(t0, 400, "prompt is not supported", param="prompt")
        lang = get("language") or a.language
        if lang not in LANGS:
            return self._fail(t0, 400, f"unsupported language {lang[:20]!r} (supported: {', '.join(LANGS)})", param="language")
        temp = get("temperature")
        if temp not in (None, ""):
            try:
                tv = float(temp)
            except ValueError:
                tv = None
            if tv != 0.0:
                return self._fail(t0, 400, "only temperature 0 is supported", lang, param="temperature")
        mode = get("mode") or a.default_mode
        if mode not in MODES:
            return self._fail(t0, 400, f"unknown mode {mode[:20]!r} ({', '.join(MODES)})", lang, param="mode")
        try:
            vad = form_bool(get("vad_filter") or "true", "vad_filter")
            agc = form_bool(get("vad_agc") or "true", "vad_agc")
            seq = form_bool(get("vad_sequential") or "false", "vad_sequential")
            tidy = form_bool(get("tidy") or "true", "tidy")
            if form_bool(get("condition_on_previous_text") or "false", "condition_on_previous_text"):
                return self._fail(t0, 400, "condition_on_previous_text=true is not supported (each window is decoded "
                                           "without the previous text)", lang, param="condition_on_previous_text")
            thr = float(get("vad_threshold") or 0.35)
            if not 0.0 < thr < 1.0:
                raise ValueError("vad_threshold must be between 0 and 1")
        except ValueError as e:
            return self._fail(t0, 400, str(e)[:200], lang)
        ignored = [k for k in IGNORED if fields.get(k)]
        if data is None:
            return self._fail(t0, 400, "missing form field 'file'", lang, param="file")
        if self.state != "ok":
            return self._fail(t0, 503, f"server {self.state}", lang, typ="service_unavailable")
        try:
            recover = parse_recover(get("gap_fill"), a.gap_fill)
        except ValueError as e:
            return self._fail(t0, 400, str(e)[:200], lang, param="gap_fill")
        opts = dict(vad=vad, agc=agc, threshold=thr, sequential=seq, ignored=ignored, recover=recover, tidy=tidy)
        ctx.why = "route"
        if mode == "long":
            return await self._long(request, t0, t0m, t_body, data, fname, lang, fmt, opts, short_s=0.0, ctx=ctx)
        try:
            audio, dur, in_sr, in_ch = await self.loop.run_in_executor(self.pool, decode_audio, data, a.min_seconds,
                                                                       self._utt_max())
        except AudioError as e:
            if e.status == 413 and mode == "auto" and a.max_audio_s < MAX_S:     # (longer than every path's limit)
                return self._fail(t0, 413, f"audio longer than the limit of {a.max_audio_s:.1f} s", lang, param="file")
            if e.status == 413 and mode == "auto":
                return await self._long(request, t0, t0m, t_body, data, fname, lang, fmt, opts, short_s=0.0, ctx=ctx)
            if e.status == 415 and self.prep is not None and self.prep.alive:
                # libsndfile cannot read it: the helper decodes it (PyAV); <= 30 s comes back for the utterance path
                return await self._long(request, t0, t0m, t_body, data, fname, lang, fmt, opts, short_s=MAX_S,
                                        utterance_only=(mode == "utterance"), ctx=ctx)
            return self._fail(t0, e.status, str(e), lang, param="file")
        return await self._utterance(t0, t_body, data, fname, lang, fmt, audio, dur, in_sr, in_ch, opts)

    def _utt_max(self):
        """the utterance path's length limit: 30 s, or --max-audio-s when that is lower"""
        return min(MAX_S, self.args.max_audio_s)

    # ---- speculative long jobs (--stream-upload) ----
    def _spec_opts(self, fields):
        """(mode, lang, long-path options) that the fields received so far (and the defaults) give, or None"""
        a = self.args
        get = lambda k: (fields.get(k) or [None])[-1]
        try:
            lang = get("language") or a.language
            mode = get("mode") or a.default_mode
            if lang not in LANGS or mode not in ("auto", "long"):
                return None
            vad = form_bool(get("vad_filter") or "true", "vad_filter")
            agc = form_bool(get("vad_agc") or "true", "vad_agc")
            seq = form_bool(get("vad_sequential") or "false", "vad_sequential")
            thr = float(get("vad_threshold") or 0.35)
            if not 0.0 < thr < 1.0:
                return None
            recover = parse_recover(get("gap_fill"), a.gap_fill)
        except ValueError:
            return None
        return mode, lang, dict(vad=vad, agc=agc, threshold=thr, sequential=seq, recover=recover)

    def _ogg_early(self, ctx, buf):
        """(loop) an upload still in memory that is Ogg Opus with more than SPEC_MIN_S of audio in its pages so far
        goes to a memfd at once (a 32 kbit/s file reaches STREAM_MIN only after about 17 min of audio)"""
        if ctx.ogg is None:
            if len(buf) < 4 or buf[:4] != b"OggS":
                return False
            ctx.ogg = OggHint()
        ctx.ogg.feed(lambda o, k: bytes(buf[o:o + k]), len(buf))
        return ctx.ogg.audio_s() > SPEC_MIN_S

    def _spec_progress(self, ctx, fields, up):
        """(loop) the file part of a request has grown (up.n bytes in its memfd): start a speculative job or tell the
        running one about the new bytes"""
        if ctx.spec is not None:
            if up.n - ctx.fed >= (STREAM_NOTIFY_OGG if ctx.ogg is not None else STREAM_NOTIFY):
                self.prep.feed(ctx.spec.id, up.n)
                ctx.fed = up.n
            return
        if ctx.spec_done:
            return
        a = self.args
        why = None
        o = self._spec_opts(fields)
        w = wav_hint(up.head(1 << 16))
        og = None
        if w is None:
            if ctx.ogg is None and up.head(4) == b"OggS":
                ctx.ogg = OggHint()
            if ctx.ogg is not None:
                ctx.ogg.feed(lambda o, k: os.pread(up.fd, k, o), up.n)
                og = None if ctx.ogg.bad or ctx.ogg.pre_skip is None else ctx.ogg.audio_s()
        if self.state != "ok" or self.prep is None or not self.prep.alive:
            why = "prep"
        elif o is None:
            why = "fields"
        elif w is None and og is None:
            why = "format"
        elif w is None:
            if o[0] == "auto" and og <= SPEC_MIN_S:
                return                                          # (decide when more pages have arrived)
        elif o[0] == "auto":
            rate, off, size = w
            if size is not None and size / max(rate, 1) <= SPEC_MIN_S:
                why = "short"
            elif size is None and (up.n - off) / max(rate, 1) <= SPEC_MIN_S:
                return                                          # (unknown length: decide when more has arrived)
        if why is None and self._busy_long() >= a.max_long_jobs:
            why = "busy"
        ctx.spec_done = True
        if why is not None:
            self.stream_skipped[why] += 1
            return
        _, lang, opts = o
        params = dict(vad=opts["vad"], agc=opts["agc"], threshold=opts["threshold"], sequential=opts["sequential"],
                      short_s=0.0, max_s=a.max_audio_s, min_s=a.min_seconds, verify=a.vad_verify)
        lj = LongJob(self, lang, opts["vad"], self.loop, ctx.t0m, params, recover=opts["recover"])
        lj.spec = True
        self.long_jobs.add(lj)
        try:
            self.prep.submit_fd(lj.id, up.fd, up.n, params, lj.on_event, grow=True)
        except PrepError:
            self.long_jobs.discard(lj)
            self.stream_skipped["prep"] += 1
            return
        lj.t["submitted"] = time.monotonic()
        ctx.spec, ctx.fed = lj, up.n
        self.stream["started"] += 1
        asyncio.ensure_future(self._spec_windows(lj))

    async def _spec_windows(self, lj):
        """a speculative job's windows go to the card as soon as the helper has routed it (as _long would do)"""
        try:
            r = await lj.route
        except Exception:  # noqa  (the request handles it)
            return
        if r[0] != "long":
            return
        with self.worker.sched.cv:
            if lj.seeker is None and not lj.cancelled and lj.error is None:
                lj.start_windows(self.worker)
        if self.state == "ok" and not lj.registered and not lj.cancelled and lj.seeker is not None:
            self.worker.sched.add_long(lj)

    def _spec_drop(self, ctx, why):
        """(loop) the request does not keep its speculative job"""
        lj, ctx.spec = ctx.spec, None
        self.long_jobs.discard(lj)
        if self.prep is not None:
            self.prep.cancel(lj.id)
        lj.release()
        reason = f"helper:{lj.spec_reason}" if lj.spec_reason else why
        self.stream_restarted[reason] += 1
        ctx.restart = reason

    def _uvad_start(self, audio, opts):
        """(loop) utterance VAD: send the samples the card got to the helper (prep_helper "vad" op). Returns
        (job id, future of its event) or (None, fail-open reason)."""
        p = self.prep
        if p is None or not p.alive:
            return None, f"helper {self.prep_state}"
        jid = f"u{next(self.uvad_ids)}"
        fut = self.loop.create_future()
        fut.add_done_callback(_quiet)
        loop = self.loop

        def handler(ev, fd):                                  # (helper reader thread)
            if fd is not None:
                os.close(fd)
            loop.call_soon_threadsafe(_resolve, fut, ev, None)
        try:
            fd = os.memfd_create("asr-utt-vad", os.MFD_CLOEXEC)
            try:
                b, off = memoryview(audio).cast("B"), 0
                while off < len(b):
                    off += os.pwrite(fd, b[off:], off)
                p.vad(jid, fd, len(audio), dict(threshold=opts["threshold"], agc=opts["agc"]), handler)
            finally:
                os.close(fd)
        except (OSError, PrepError) as e:
            return None, f"submit: {str(e)[:80]}"
        return jid, fut

    async def _uvad_verdict(self, uv):
        """(loop) wait for the utterance VAD's event (at most UTT_VAD_WAIT_S once the card is done): server.vad dict
        with speech true / false, or null and the reason (fail open: the card's answer stands; counted)"""
        jid, fut = uv
        t = time.perf_counter()
        out = dict(mode=self.args.utterance_vad, filter=True, consulted=True, speech=None, regions=None)
        kind = None                                           # fail-open class: helper | timeout | vad
        if jid is None:
            kind, out["reason"] = "helper", fut
        else:
            try:
                ev = await asyncio.wait_for(asyncio.shield(fut), UTT_VAD_WAIT_S)
            except asyncio.TimeoutError:
                if self.prep is not None:
                    self.prep.cancel(jid)
                ev = None
            if ev is None:
                kind, out["reason"] = "timeout", f"no verdict within {UTT_VAD_WAIT_S:g} s after the card"
            elif ev.get("ev") == "error":                     # (the helper exited)
                kind, out["reason"] = "helper", f"helper: {str(ev.get('message', ''))[:100]}"
            elif ev.get("error") is not None:
                kind, out["reason"] = "vad", f"vad: {ev['error']}"
            else:
                out.update(speech=ev["regions"] > 0, regions=ev["regions"], speech_s=ev.get("speech_s"),
                           max_prob=ev.get("max_prob"), ms=ev.get("ms"))
        out["wait_ms"] = round((time.perf_counter() - t) * 1e3, 3)   # (after the card was done)
        self.uvad["consulted"] += 1
        if kind is not None:
            self.uvad_failed[kind] += 1
        else:
            self.uvad["kept" if out["speech"] else "empty"] += 1
        return out

    async def _utterance(self, t0, t_body, data, fname, lang, fmt, audio, dur, in_sr, in_ch, opts):
        a = self.args
        t_dec = time.perf_counter()
        if self.state != "ok":
            return self._fail(t0, 503, f"server {self.state}", lang, dur, typ="service_unavailable")
        if self.worker.q.qsize() >= a.max_queue:
            return self._fail(t0, 503, "too many requests waiting", lang, dur, typ="service_unavailable")
        key = upload_key(data)                                # seeds the fallback's sampling, deterministic per upload
        fut = self.loop.create_future()
        self.worker.q.put(Job(audio, lang, key, fut, self.loop))
        # the VAD decides only whether the card's answer is kept (the samples go to the card unchanged). all: it runs
        # in the helper while the card decodes; phrase: only for a stock-phrase answer, once the card is done
        mode = a.utterance_vad if opts["vad"] else "off"
        uv = self._uvad_start(audio, opts) if mode == "all" else None
        try:
            text, ids, m, queue_ms, worker_ms = await fut
        except ShutdownError:
            return self._fail(t0, 503, "server stopping", lang, dur, typ="service_unavailable")
        except Exception as e:  # noqa
            return self._fail(t0, 500, f"pipeline error: {type(e).__name__}", lang, dur, typ="server_error")
        if mode == "phrase" and is_stock_phrase(text, lang):
            uv = self._uvad_start(audio, opts)
        if uv is not None:
            vinfo = await self._uvad_verdict(uv)
        else:
            if mode == "phrase":
                self.uvad["skip"] += 1
            elif not opts["vad"]:
                self.uvad["off"] += 1
            vinfo = dict(mode=a.utterance_vad, filter=opts["vad"], consulted=False, speech=None)
        empty = vinfo["speech"] is False
        if empty:                                             # no speech region: the empty answer
            text, ids = "", []
        t_done = time.perf_counter()
        if fmt == "text":
            resp = web.Response(text=text + "\n", content_type="text/plain", charset="utf-8")
        elif fmt == "json":
            resp = web.json_response({"text": text}, dumps=lambda o: json.dumps(o, ensure_ascii=False))
        elif fmt in ("srt", "vtt"):
            resp = self._subs([] if empty else [dict(start=0.0, end=dur, text=text)], fmt)
        else:
            metrics = {k: v for k, v in m.items() if isinstance(v, (int, float, bool, type(None))) or k == "guard_used"
                       or (k == "rewind_at")}
            if "attempts" in m:
                metrics["attempts"] = [{k: v for k, v in x.items() if k != "hyp"} for x in m["attempts"]]
            srv = dict(recv_ms=(t_body - t0) * 1e3, decode_ms=(t_dec - t_body) * 1e3, queue_ms=queue_ms,
                       worker_ms=worker_ms, handler_ms=(time.perf_counter() - t0) * 1e3, input_rate=in_sr,
                       input_channels=in_ch, **metrics)
            srv = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in srv.items()}
            srv["vad"] = vinfo
            temp, cr = m.get("temp", 0.0), m.get("cr", 0.0)
            if m.get("guard_used") == "ts":                   # the guard's timestamp-mode pass (greedy) gave the text
                temp, cr = 0.0, LF.compression_ratio(text)
            segs = [dict(id=0, seek=0, start=0.0, end=round(dur, 3), text=text, tokens=ids,
                         temperature=temp, compression_ratio=round(cr, 3), window=0)]
            body = dict(task="transcribe", language=LANG_NAME[lang], duration=round(dur, 3), text=text, ids=ids,
                        segments=[] if empty else segs, server=srv)
            resp = web.json_response(body, dumps=lambda o: json.dumps(o, ensure_ascii=False))
        self.served += 1
        extra = f" file={fname!r} text={text!r}" if a.log_text else ""
        vtag = ("skip" if mode == "phrase" else "off") if uv is None else \
            "failopen" if vinfo["speech"] is None else "EMPTY" if empty else "speech"
        self._log_req(lang, dur, 200, t0, queue_ms, extra + f" wall_ms={m['wall_ms']:.1f} vad={vtag}")
        return resp

    @staticmethod
    def _subs(segments, fmt):
        return web.Response(text=LF.subtitles(segments, fmt == "vtt"), charset="utf-8",
                            content_type="text/vtt" if fmt == "vtt" else "application/x-subrip")

    async def _long(self, request, t0, t0m, t_body, data, fname, lang, fmt, opts, short_s, utterance_only=False,
                    ctx=None):
        a = self.args
        if self.prep is None or not self.prep.alive:
            if ctx is not None:
                ctx.why = "prep"
            return self._fail(t0, 503, f"the prep helper is not available ({self.prep_state}); long audio cannot be "
                                       "processed", lang, typ="service_unavailable")
        if not utterance_only and self._busy_long(ctx.spec if ctx is not None else None) >= a.max_long_jobs:
            if ctx is not None:
                ctx.why = "busy"
            return self._fail(t0, 503, "too many long jobs in progress", lang, typ="service_unavailable")
        max_s = self._utt_max() if utterance_only else a.max_audio_s
        params = dict(vad=opts["vad"], agc=opts["agc"], threshold=opts["threshold"], sequential=opts["sequential"],
                      short_s=short_s, max_s=max_s, min_s=a.min_seconds, verify=a.vad_verify)
        sp = ctx.spec if ctx is not None else None
        if sp is not None:
            # the speculative job is kept only if it is exactly the job this request submits now
            same = (short_s == 0.0 and not utterance_only and sp.lang == lang and sp.params == params
                    and sp.recover == opts.get("recover"))
            with self.worker.sched.cv:
                keep = same and sp.error is None and not sp.cancelled
                sp.adopted = keep
            if keep:
                ctx.spec = None
                self.stream["kept"] += 1
                res = await self._long_job(request, t0, t_body, data, fname, lang, fmt, opts, short_s, utterance_only,
                                           sp, adopted=True)
                if res is not None:
                    return res
                ctx.spec = sp                                  # (the helper did not confirm it: start again)
                self.stream["kept"] -= 1
                ctx.why = "helper"
            else:
                ctx.why = "helper" if same else "fields" if short_s == 0.0 and not utterance_only else "route"
            self._spec_drop(ctx, ctx.why)
        lj = LongJob(self, lang, opts["vad"], self.loop, t0m, params, recover=opts.get("recover"))
        lj.restarted = ctx.restart if ctx is not None else None
        return await self._long_job(request, t0, t_body, data, fname, lang, fmt, opts, short_s, utterance_only, lj)

    async def _long_job(self, request, t0, t_body, data, fname, lang, fmt, opts, short_s, utterance_only, lj,
                        adopted=False):
        """one long job for this request (a new one, or the speculative one it keeps: adopted). None = the kept
        speculative job turned out not to be exact: the caller starts a new job."""
        self.long_jobs.add(lj)
        try:
            if not adopted:
                try:
                    if isinstance(data, MemUpload):
                        self.prep.submit_fd(lj.id, data.fd, data.n, lj.params, lj.on_event)
                    else:
                        self.prep.submit(lj.id, data, lj.params, lj.on_event)
                except PrepError as e:
                    return self._fail(t0, 503, str(e), lang, typ="service_unavailable")
                lj.t["submitted"] = time.monotonic()
            try:
                r = await lj.route
            except SpecRestart:
                return None
            except AudioError as e:
                if e.status == 413 and utterance_only:
                    e = AudioError(413, f"audio longer than the limit of {self._utt_max():.1f} s for the utterance path "
                                        "(mode=utterance)")
                if not utterance_only and short_s == 0.0:      # (a request routed to the long path)
                    self.long["failed" if e.status >= 500 else "rejected"] += 1
                self.prep.cancel(lj.id)                        # (harmless if the helper ended it itself)
                return self._fail(t0, e.status, str(e), lang, param="file" if e.status != 500 else None,
                                  typ="server_error" if e.status >= 500 else "invalid_request_error")
            except ShutdownError:
                return self._fail(t0, 503, "server stopping", lang, typ="service_unavailable")
            if r[0] == "short":                                # whole file <= 30 s: the utterance path
                audio = lj.pcm.window(0, r[1])
                lj.pcm.close()
                return await self._utterance(t0, t_body, data, fname, lang, fmt, audio, r[1] / SR,
                                             lj.info.get("input_rate"), lj.info.get("input_channels"), opts)
            if utterance_only:
                self.prep.cancel(lj.id)
                return self._fail(t0, 413, f"audio longer than the limit of {self._utt_max():.1f} s for the utterance "
                                           "path (mode=utterance)", lang, param="file")
            with self.worker.sched.cv:
                if lj.seeker is None:                          # (a kept speculative job may have its windows)
                    lj.start_windows(self.worker)
            if self.state != "ok":
                self.prep.cancel(lj.id)
                return self._fail(t0, 503, f"server {self.state}", lang, typ="service_unavailable")
            if not lj.registered:
                self.worker.sched.add_long(lj)
            # wait, and cancel the job when the client goes away
            while True:
                done, _ = await asyncio.wait({lj.fut}, timeout=0.25)
                if done:
                    break
                tr = request.transport
                if tr is None or tr.is_closing():
                    with self.worker.sched.cv:
                        lj.cancelled = True
                        lj.finish_if_done()
                        self.worker.sched.cv.notify_all()
                    self.prep.cancel(lj.id)
                    self.long["cancelled"] += 1
                    self._log_long(lj, 499, t0, t_body, None)
                    try:
                        await lj.fut
                    except Exception:  # noqa
                        pass
                    return web.Response(status=499)
            try:
                lj.fut.result()
            except SpecRestart:
                return None
            except ShutdownError:
                self.prep.cancel(lj.id)
                return self._fail(t0, 503, "server stopping", lang, lj.n and lj.n / SR, typ="service_unavailable")
            except Cancelled:
                return self._fail(t0, 503, "job cancelled", lang, typ="service_unavailable")
            except AudioError as e:
                self.long["failed" if e.status >= 500 else "rejected"] += 1
                self.prep.cancel(lj.id)                        # (a host error: the helper would go on; harmless if
                return self._fail(t0, e.status, str(e), lang, lj.n and lj.n / SR,     # it ended the job itself)
                                  typ="server_error" if e.status >= 500 else "invalid_request_error")
            except Exception as e:  # noqa
                self.long["failed"] += 1
                self.prep.cancel(lj.id)
                return self._fail(t0, 500, f"pipeline error: {type(e).__name__}", lang, typ="server_error")
            return self._long_response(lj, t0, t_body, fname, lang, fmt, opts)
        finally:
            self.long_jobs.discard(lj)
            lj.release()

    def _timing(self, lj, t0, t_body, t_end):
        """timing breakdown of a long job (s; times "..._at_s" from the start of the request)."""
        t, c, vs = lj.t, lj.card, lj.vad_stats
        rel = lambda k: round(t[k] - lj.t0, 3) if k in t else None
        sk = lj.seeker
        stops = {k[5:]: v for k, v in sk.counts.items() if k.startswith("stop_")}
        rules = {k[5:]: v for k, v in sk.counts.items() if k.startswith("rule_")}
        dur = (lj.n or 0) / SR
        total = t_end - lj.t0
        vad_cpu = sum(vs.get(k) or 0.0 for k in ("agc_cpu_s", "vad_cpu_s", "rnn_cpu_s", "scan_cpu_s", "check_cpu_s"))
        return dict(
            total_s=round(total, 3), upload_parse_s=round(t_body - t0, 3),
            decode_s=round(getattr(lj, "decode_s", 0.0), 3), decoded_at_s=rel("decoded"),
            vad=dict(filter=lj.vad, threshold=lj.params["threshold"], agc=lj.params["agc"],
                     mode=("sequential" if lj.params["vad"] else "none") if lj.params["sequential"] else "parallel", cpu_s=round(vad_cpu, 3),
                     agc_cpu_s=vs.get("agc_cpu_s"), silero_cpu_s=vs.get("vad_cpu_s"), silero_rnn_cpu_s=vs.get("rnn_cpu_s"),
                     first_region_at_s=rel("first_region"),
                     last_region_at_s=rel("last_region"), done_at_s=rel("vad_done"), regions=lj.n_regions,
                     streamed=vs.get("n_sent_streaming"), check=vs.get("check"),
                     **({"probs_exact": vs.get("probs_exact"), "verify_regions": vs.get("verify_regions")}
                        if lj.params.get("verify") else {})),
            features_s=round(c["feat_ms"] / 1e3, 3), card_encode_s=round(c["enc_ms"] / 1e3, 3),
            card_ts_pass_s=round(c["ts_ms"] / 1e3, 3), card_window_s=round(c["wall_ms"] / 1e3, 3),
            first_window_at_s=rel("first_window"), last_window_at_s=rel("last_window"),
            starved_s=round(lj.starved, 3), waiting_behind_others_s=round(lj.wait_others, 3),
            assembly_s=round(t_end - t["last_window"], 3) if "last_window" in t else None,
            windows=len(sk.windows), tokens=int(c["tokens"]), stops=stops, rules=rules,
            tail_skipped=sk.counts.get("tail_skipped", 0), no_progress=sk.counts.get("no_progress", 0),
            recover=dict(parts=sorted(lj.recover or {}), not_applied=_not_applied(lj), regions_without_speech=lj.no_speech,
                         extra_windows=sum(1 for x in sk.windows if x["tag"] in ("S", "F")),
                         **{k: sk.counts.get(k, 0) for k in ("phrase_windows", "sparse_segments", "sparse_replaced",
                                                             "fill_units", "fill_used", "fill_empty", "fill_phrase_dropped")}),
            audio_s_per_wall_s=round(dur / total, 1) if total > 0 else None, input=lj.info,
            stream=dict(mode=self.args.stream_upload, streamed=lj.spec, restarted=lj.restarted,
                        started_at_s=rel("submitted") if lj.spec else None, upload_end_at_s=round(t_body - t0, 3),
                        verified_at_s=rel("verified"),
                        first_window_before_upload_end_s=round(t_body - t0 - (t["first_window"] - lj.t0), 3)
                        if "first_window" in t else None,
                        vad_done_after_upload_end_s=round(t["vad_done"] - lj.t0 - (t_body - t0), 3)
                        if "vad_done" in t else None))

    def _log_long(self, lj, status, t0, t_body, tm, extra=""):
        dur = (lj.n or 0) / SR
        if tm is None:
            log(f"LONG id={lj.id} lang={lj.lang} audio_s={dur:.2f} status={status} total_s={time.monotonic() - lj.t0:.3f} "
                f"windows={len(lj.seeker.windows) if lj.seeker else 0}")
            return
        v = tm["vad"]
        log(f"LONG id={lj.id} lang={lj.lang} audio_s={dur:.2f} status={status} total_s={tm['total_s']} "
            f"upload_parse_s={tm['upload_parse_s']} decode_s={tm['decode_s']} clipped={tm['input'].get('clipped')} "
            f"vad_cpu_s={v['cpu_s']} "
            f"first_region_at_s={v['first_region_at_s']} last_region_at_s={v['last_region_at_s']} "
            f"features_s={tm['features_s']} encode_s={tm['card_encode_s']} ts_pass_s={tm['card_ts_pass_s']} "
            f"starved_s={tm['starved_s']} waiting_s={tm['waiting_behind_others_s']} first_window_at_s={tm['first_window_at_s']} "
            f"assembly_s={tm['assembly_s']} windows={tm['windows']} tokens={tm['tokens']} stops={json.dumps(tm['stops'])} "
            f"regions={v['regions']} vad_check={v['check']} x={tm['audio_s_per_wall_s']} "
            f"recover={','.join(tm['recover']['parts']) or 'off'} extra_windows={tm['recover']['extra_windows']} "
            f"streamed={int(tm['stream']['streamed'])} restarted={tm['stream']['restarted'] or '-'} "
            f"upload_end_at_s={tm['stream']['upload_end_at_s']} vad_done_after_upload_s={tm['stream']['vad_done_after_upload_end_s']}"
            + extra)

    def _long_response(self, lj, t0, t_body, fname, lang, fmt, opts):
        sk = lj.seeker
        if opts.get("tidy", True):                         # copies; sk.segments / sk.windows stay as decoded
            segs, tc = LF.tidy(sk.segments, sk.windows, lang)
            tinfo = dict(on=True, **tc)
        else:
            segs, tc, tinfo = sk.segments, None, dict(on=False)
        text = LF.full_text(segs)
        dur = (lj.n or 0) / SR
        if fmt == "text":
            resp = web.Response(text=text + "\n", content_type="text/plain", charset="utf-8")
        elif fmt == "json":
            resp = web.json_response({"text": text}, dumps=lambda o: json.dumps(o, ensure_ascii=False))
        elif fmt in ("srt", "vtt"):
            resp = self._subs(segs, fmt)
        else:
            resp = None
        tm = self._timing(lj, t0, t_body, time.monotonic())
        if resp is None:
            srv = dict(tm, path="long", ignored=opts["ignored"], tidy=tinfo,
                       windows_detail=[[w["start"], w["end"], w["next"], w["stop"], w["rule"], w["tokens"], w["n_ts"]]
                                       + ([w["tag"]] if lj.recover else []) for w in sk.windows])
            body = dict(task="transcribe", language=LANG_NAME[lang], duration=round(dur, 3), text=text,
                        segments=LF.api_segments(segs, sk.windows), server=srv)
            resp = web.json_response(body, dumps=lambda o: json.dumps(o, ensure_ascii=False))
        self.served += 1
        self.long["served"] += 1
        self.long["audio_s"] += dur
        nz = tc is not None and (tc["clamped"] or tc["dropped"] or tc["trimmed"])
        self._log_long(lj, 200, t0, t_body, tm, f" tidy={tc['clamped']}/{tc['dropped']}/{tc['trimmed']}" if nz else "")
        if self.args.log_text:
            log(f"LONG id={lj.id} file={fname!r} text={text[:2000]!r}")
        return resp


class ShutdownError(Exception):
    pass


async def amain(args):
    srv = Server(args)
    srv.loop = asyncio.get_running_loop()
    srv.stop_event = asyncio.Event()
    app = web.Application(middlewares=[srv.middleware], client_max_size=srv.limit + 65536)
    app.router.add_get("/health", srv.health)
    app.router.add_post("/v1/audio/transcriptions", srv.transcriptions)
    app.router.add_get("/v1/models", srv.models)
    app.router.add_get("/v1/models/{model}", srv.models)
    runner = web.AppRunner(app, access_log=None, handler_cancellation=False)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port, shutdown_timeout=30.0)
    try:
        await site.start()
    except OSError as e:
        log(f"ERR cannot listen on {args.host}:{args.port}: {e}")
        await runner.cleanup()
        return 1
    log(f"INFO listening on http://{args.host}:{args.port} (pid {os.getpid()}, API key {'required' if srv.key else 'not set'})")
    for s in (signal.SIGTERM, signal.SIGINT):
        srv.loop.add_signal_handler(s, srv.request_stop, s.name)
    threading.Thread(target=srv.start_prep, daemon=True, name="prep-start").start()
    srv.worker.start()
    await srv.stop_event.wait()
    if srv.state == "failed":
        log("INFO start-up failed; shutting down")
    else:
        srv.state = "stopping"
        srv.worker.stop_flag = True
    # waiting requests and long jobs: 503; the running item finishes; then the worker closes the device
    n = 0
    while True:
        try:
            job = srv.worker.q.get_nowait()
        except queue.Empty:
            break
        if job is not None:
            _resolve(job.fut, None, ShutdownError())
            n += 1
    nl = 0
    with srv.worker.sched.cv:
        for lj in list(srv.long_jobs):
            if not lj.finished:
                lj.error = ShutdownError()
                _resolve(lj.route, None, ShutdownError())
                lj.finish_if_done()
                nl += 1
    if n or nl:
        log(f"INFO {n} waiting requests and {nl} long jobs answered 503")
    srv.worker.q.put(None)
    await srv.loop.run_in_executor(None, srv.worker.join)
    await asyncio.sleep(0.2)                                 # (responses of the 503s go out)
    await runner.cleanup()
    srv.pool.shutdown(wait=True)
    if srv.prep is not None:
        srv.prep.close()
    log(f"INFO stopped (exit {srv.exit_code}); served {srv.served}, long {dict(srv.long)}, errors {dict(srv.errors)}")
    return srv.exit_code


def main():
    ap = argparse.ArgumentParser(description="OpenAI-compatible transcription server (Whisper large-v3-turbo on Blackhole)")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--language", choices=LANGS, default="en", help="language when a request names none (no detection)")
    ap.add_argument("--default-mode", choices=MODES, default="auto", help="mode when a request names none")
    ap.add_argument("--max-upload-mb", type=float, default=2048.0)
    ap.add_argument("--max-audio-s", type=float, default=14400.0, help="longer audio -> 413 (long path)")
    ap.add_argument("--max-queue", type=int, default=64, help="utterance requests waiting for the device before 503")
    ap.add_argument("--max-long-jobs", type=int, default=8, help="long jobs in progress before 503")
    ap.add_argument("--min-seconds", type=float, default=0.1, help="shorter audio -> 400")
    ap.add_argument("--prep-python", default="/opt/asr-prep/venv/bin/python",
                    help="Python of the prep helper's environment (tools/make_prep_env.sh)")
    ap.add_argument("--vad-threads", type=int, default=6, help="Silero threads in the prep helper")
    ap.add_argument("--vad-verify", action="store_true",
                    help="diagnostic: after each long job the helper also runs the VAD as one sequential call and the "
                         "response reports server.vad.probs_exact / verify_regions (slower)")
    ap.add_argument("--warmup-audio", help="also warm up on this audio file (twice per language)")
    ap.add_argument("--log-text", action="store_true", help="log file names and transcripts")
    ap.add_argument("--opus-workers", type=int, default=4,
                    help="decoder worker processes per mono Ogg Opus long job in the helper (0: one sequential decoder)")
    ap.add_argument("--stream-upload", choices=("on", "off"), default="on",
                    help="start the long path while a large WAV or an Ogg Opus upload is still arriving (speculative; the answer is "
                         "the same as with off)")
    ap.add_argument("--utterance-vad", choices=("phrase", "all", "off"), default="phrase",
                    help="utterance path with vad_filter=true, the long path's VAD in the helper as a decision only (the card's "
                         "input is unchanged): phrase (default) = consulted only when the card's final text is a stock phrase, "
                         "empty answer when it finds no speech region; all = consulted on every request, no speech region "
                         "alone -> empty answer (costs real speech: 11 of 3,500 held-out clips with speech came back empty); "
                         "off = never")
    ap.add_argument("--gap-fill", default="on",
                    help="long-path recovery when a request has no gap_fill field: on (default: all parts), off (method B exactly) "
                         "or a comma list of level, pre, phrase, fill, sparse (docs/SERVER.md)")
    args = ap.parse_args()
    if args.warmup_audio and not os.path.isfile(args.warmup_audio):
        ap.error(f"--warmup-audio: no such file {args.warmup_audio}")
    try:
        parse_recover(None, args.gap_fill)
    except ValueError as e:
        ap.error(f"--gap-fill: {e}")
    import sram_whisper  # noqa: F401  (ttnn / torch / transformers imported before the signal handlers are set)
    rc = asyncio.run(amain(args))
    sys.stdout.flush()
    sys.exit(rc)


if __name__ == "__main__":
    main()
