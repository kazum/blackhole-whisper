"""OpenAI-compatible transcription server for the Blackhole Whisper pipeline (sram_whisper.SramWhisper).

Start (inside the container, cwd /tt; normally through tools/serve.sh start|stop|status):
  python3 /work/serve.py [--host 127.0.0.1] [--port 9000] [--language en] [--max-upload-mb 64] [--max-queue 64]
                         [--min-seconds 0.1] [--warmup-audio FILE] [--log-text]
  Environment ASR_API_KEY (optional): if set, every /v1/* request needs "Authorization: Bearer <key>".

API
  POST /v1/audio/transcriptions   multipart/form-data
    file             required; audio that libsndfile decodes from memory: WAV (PCM / float), FLAC, OGG (Vorbis, Opus),
                     MP3, AIFF, ...; anything else -> 415. Mixed to mono (channel mean), resampled to 16 kHz with soxr
                     (quality HQ) only when the rate differs: a 16 kHz mono file reaches the pipeline with exactly the
                     samples soundfile.read(path, dtype="float32") gives.
                     Longer than 30.0 s -> 413 (no splitting); shorter than --min-seconds or no samples -> 400;
                     upload larger than --max-upload-mb -> 413; non-finite samples -> 400.
    language         ja | en (default --language, en); anything else -> 400
    model            accepted and ignored
    response_format  json (default: {"text": ...}) | text (text/plain) | verbose_json:
                     {"task", "language" (japanese/english), "duration", "text", "ids" (token ids incl. end of text),
                      "segments": [one segment 0 .. duration with the tokens], "server": {timings in ms of this
                      request (recv, decode, queue, worker, handler) and the pipeline's metrics dict (feat_ms, enc_ms,
                      reload_ms, prefix_ms, loop_ms, wall_ms, tokens, cr, fallback, temp, early_stop, rewinds, guard,
                      guard_used, ...; text fields left out), "fe_frames" (front-end length bucket)}}
                     srt / vtt -> 400 (not supported); other values -> 400
    temperature      absent or 0 (greedy with the pipeline's own fallback); anything else -> 400
    prompt, timestamp_granularities[] -> 400 (not supported)
  GET /health      {"status": starting | ok | stopping | failed, "languages", "default_language", "in_flight"
                    (waiting + running), "waiting", "running", "served", "errors" {status: count}, "uptime_s",
                    "startup" {phase: s}}; HTTP 200 when ok, 503 otherwise
  Errors: {"error": {"message", "type", "param", "code"}} with status 400 / 401 / 404 / 405 / 413 / 415 / 500 / 503.
  The fallback's sampling seed is derived from the uploaded bytes (the batch tool seeds by file name).

Design: one worker thread owns the device - it opens it, builds the pipeline exactly as sram_whisper.py's __main__
does with its defaults (encoder fast12, lookahead 2, fallback, loop escape, guard phrase, fast features, encoder mode
trace, prompt trace, hot counts; ja = vocab/keep_ja_100.json, en = vocab/keep_en_script.json in one process), warms up
on synthetic audio and serves a queue one request at a time; it closes the device on shutdown. The asyncio loop only
parses requests, decodes audio (thread pool, no ttnn) and waits. SIGTERM / SIGINT: no new requests (503), waiting ones
get 503, the running one finishes, ttnn.close_mesh_device, exit 0. A pipeline exception answers 500 and stops the
server (exit 1): the card state is then unknown.

Warm-up (no request pays compile or capture time): per language, one synthetic utterance per front-end length class
(FE_SHORT buckets 768 .. 2560 frames and the full 3000), twice; in between, per language one utterance through the
host-driven paths (first-token redo, timestamp-mode guard pass, a sampling pass). The first utterance captures the
encoder traces of every bucket; each language's first utterance captures its token traces and prompt trace.
--warmup-audio FILE adds that file (twice per language).
"""
import argparse, asyncio, collections, hmac, io, json, os, queue, signal, sys, threading, time, zlib

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import soundfile as sf
import soxr
from aiohttp import web, BodyPartReader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LANGS = ("ja", "en")                           # construction order as `sram_whisper.py ja ... --lang2 en`
KEEP = {"ja": "keep_ja_100.json", "en": "keep_en_script.json"}
LANG_NAME = {"ja": "japanese", "en": "english"}
SR, MAX_S = 16000, 30.0


def log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()) + f" {msg}", flush=True)


def err(status, message, typ="invalid_request_error", param=None, headers=None):
    return web.json_response({"error": {"message": message, "type": typ, "param": param, "code": None}},
                             status=status, headers=headers)


class AudioError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def decode_audio(data, min_s, max_s=MAX_S):
    """bytes -> (float32 mono 16 kHz samples, duration s, input rate, channels). Raises AudioError."""
    if not data:
        raise AudioError(400, "the uploaded file is empty")
    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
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
    dur = len(x) / sr
    if dur > max_s:
        raise AudioError(413, f"audio longer than the limit of {max_s:.1f} s (long audio is not split by this server)")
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


class Job:
    __slots__ = ("audio", "lang", "key", "fut", "loop", "t_enq")

    def __init__(self, audio, lang, key, fut, loop):
        self.audio, self.lang, self.key, self.fut, self.loop = audio, lang, key, fut, loop
        self.t_enq = time.perf_counter()


class Worker(threading.Thread):
    """Owns the device: every ttnn call of this process happens in run()."""

    def __init__(self, srv, args):
        super().__init__(name="device-worker", daemon=False)
        self.srv, self.args = srv, args
        self.q = queue.Queue()
        self.running = 0
        self.stop_flag = False
        self.startup = {}
        self.w = self.dev = None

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
        if ok:
            self.srv.from_worker(self.srv.ready)
            self._serve()
        if self.dev is not None:
            t = time.perf_counter()
            try:
                ttnn.close_mesh_device(self.dev)
                log(f"INFO device closed ({time.perf_counter() - t:.2f} s)")
            except Exception as e:  # noqa
                log(f"ERR close_mesh_device: {e}")
                self.srv.exit_code = 1
        self.srv.from_worker(self.srv.worker_done)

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

    def _serve(self):
        while True:
            job = self.q.get()
            if job is None:
                return
            if job.fut.cancelled():
                continue
            self.running = 1
            t1 = time.perf_counter()
            try:
                text, ids, m = self.w.transcribe(job.audio, job.key, language=job.lang)
                m["fe_frames"] = int(getattr(self.w.enc_pipe, "next_m", 0))
                res = (text, ids, m, (t1 - job.t_enq) * 1e3, (time.perf_counter() - t1) * 1e3)
                job.loop.call_soon_threadsafe(_resolve, job.fut, res, None)
            except Exception as e:  # noqa
                import traceback
                traceback.print_exc()
                log(f"ERR pipeline: {type(e).__name__}: {str(e)[:500]}; stopping the server")
                job.loop.call_soon_threadsafe(_resolve, job.fut, None, e)
                self.srv.exit_code = 1
                self.srv.from_worker(self.srv.request_stop, "pipeline error")
                self.running = 0
                return
            self.running = 0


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
        self.key = os.environ.get("ASR_API_KEY") or None
        self.limit = int(args.max_upload_mb * 1024 * 1024)
        self.loop = None
        self.stop_event = None
        self.worker = Worker(self, args)
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="audio-decode")

    # ---- called from the worker through the loop ----
    def from_worker(self, fn, *a):
        if self.loop is not None:
            self.loop.call_soon_threadsafe(fn, *a)

    def ready(self):
        if self.state == "starting":
            self.state = "ok"
            self.worker.startup["total_s"] = round(time.perf_counter() - self.t0, 2)
            log(f"INFO ready: languages {','.join(LANGS)} (default {self.args.language}), start-up {self.worker.startup}")

    def failed(self, code):
        self.state, self.exit_code = "failed", code
        self.stop_event.set()

    def request_stop(self, why):
        if self.state in ("stopping",):
            log(f"INFO {why}: already stopping")
            return
        log(f"INFO {why}: stopping (running request finishes, waiting requests get 503)")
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
        body = dict(status=self.state, languages=list(LANGS), default_language=self.args.language,
                    in_flight=waiting + w.running, waiting=waiting, running=w.running, served=self.served,
                    errors=dict(self.errors), uptime_s=round(time.time() - self.t_start, 1), startup=w.startup,
                    model="whisper-large-v3-turbo")
        return web.json_response(body, status=200 if self.state == "ok" else 503)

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

    async def transcriptions(self, request):
        t0 = time.perf_counter()
        a = self.args
        if self.state != "ok":
            return self._fail(t0, 503, f"server {self.state}", typ="service_unavailable")
        if not request.content_type.startswith("multipart/form-data"):
            return self._fail(t0, 400, "expected multipart/form-data")
        if request.content_length is not None and request.content_length > self.limit + 65536:
            return self._fail(t0, 413, f"upload larger than the limit of {a.max_upload_mb:g} MB")
        fields, data, fname = {}, None, None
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
                    buf = bytearray()
                    while True:
                        chunk = await part.read_chunk(1 << 20)
                        if not chunk:
                            break
                        buf += chunk
                        if len(buf) > self.limit:
                            return self._fail(t0, 413, f"upload larger than the limit of {a.max_upload_mb:g} MB", param="file")
                    data, fname = bytes(buf), part.filename
                else:
                    v = await part.read(decode=True)
                    if len(v) > 65536:
                        return self._fail(t0, 400, f"form field {part.name!r} too large", param=part.name)
                    fields.setdefault(part.name, []).append(v.decode("utf-8", "replace").strip())
        except Exception as e:  # noqa  (client went away mid-upload, malformed body)
            return self._fail(t0, 400, f"could not read the request body ({type(e).__name__})")
        t_body = time.perf_counter()
        get = lambda k: (fields.get(k) or [None])[-1]
        fmt = get("response_format") or "json"
        if fmt in ("srt", "vtt"):
            return self._fail(t0, 400, f"response_format {fmt} is not supported (json, text, verbose_json)", param="response_format")
        if fmt not in ("json", "text", "verbose_json"):
            return self._fail(t0, 400, f"unknown response_format {fmt!r} (json, text, verbose_json)", param="response_format")
        for k in ("timestamp_granularities[]", "timestamp_granularities", "prompt"):
            if any(fields.get(k) or []):
                return self._fail(t0, 400, f"{k.rstrip('[]')} is not supported", param=k)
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
        if data is None:
            return self._fail(t0, 400, "missing form field 'file'", lang, param="file")
        try:
            audio, dur, in_sr, in_ch = await self.loop.run_in_executor(self.pool, decode_audio, data, a.min_seconds)
        except AudioError as e:
            return self._fail(t0, e.status, str(e), lang, param="file")
        t_dec = time.perf_counter()
        if self.state != "ok":
            return self._fail(t0, 503, f"server {self.state}", lang, dur, typ="service_unavailable")
        if self.worker.q.qsize() >= a.max_queue:
            return self._fail(t0, 503, "too many requests waiting", lang, dur, typ="service_unavailable")
        key = f"{zlib.crc32(data):08x}{len(data):x}"          # seeds the fallback's sampling, deterministic per upload
        fut = self.loop.create_future()
        self.worker.q.put(Job(audio, lang, key, fut, self.loop))
        try:
            text, ids, m, queue_ms, worker_ms = await fut
        except ShutdownError:
            return self._fail(t0, 503, "server stopping", lang, dur, typ="service_unavailable")
        except Exception as e:  # noqa
            return self._fail(t0, 500, f"pipeline error: {type(e).__name__}", lang, dur, typ="server_error")
        t_done = time.perf_counter()
        if fmt == "text":
            resp = web.Response(text=text + "\n", content_type="text/plain", charset="utf-8")
        elif fmt == "json":
            resp = web.json_response({"text": text}, dumps=lambda o: json.dumps(o, ensure_ascii=False))
        else:
            metrics = {k: v for k, v in m.items() if isinstance(v, (int, float, bool, type(None))) or k == "guard_used"
                       or (k == "rewind_at")}
            if "attempts" in m:
                metrics["attempts"] = [{k: v for k, v in x.items() if k != "hyp"} for x in m["attempts"]]
            srv = dict(recv_ms=(t_body - t0) * 1e3, decode_ms=(t_dec - t_body) * 1e3, queue_ms=queue_ms,
                       worker_ms=worker_ms, handler_ms=(time.perf_counter() - t0) * 1e3, input_rate=in_sr,
                       input_channels=in_ch, **metrics)
            srv = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in srv.items()}
            body = dict(task="transcribe", language=LANG_NAME[lang], duration=round(dur, 3), text=text, ids=ids,
                        segments=[dict(id=0, seek=0, start=0.0, end=round(dur, 3), text=text, tokens=ids,
                                       temperature=m.get("temp", 0.0), compression_ratio=round(m.get("cr", 0.0), 3))],
                        server=srv)
            resp = web.json_response(body, dumps=lambda o: json.dumps(o, ensure_ascii=False))
        self.served += 1
        extra = f" file={fname!r} text={text!r}" if a.log_text else ""
        self._log_req(lang, dur, 200, t0, queue_ms, extra + f" wall_ms={m['wall_ms']:.1f}")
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
    srv.worker.start()
    await srv.stop_event.wait()
    if srv.state == "failed":
        log("INFO start-up failed; shutting down")
    else:
        srv.state = "stopping"
        srv.worker.stop_flag = True
    # waiting requests: 503; the running one finishes; then the worker closes the device
    n = 0
    while True:
        try:
            job = srv.worker.q.get_nowait()
        except queue.Empty:
            break
        if job is not None:
            _resolve(job.fut, None, ShutdownError())
            n += 1
    if n:
        log(f"INFO {n} waiting requests answered 503")
    srv.worker.q.put(None)
    await srv.loop.run_in_executor(None, srv.worker.join)
    await runner.cleanup()
    srv.pool.shutdown(wait=True)
    log(f"INFO stopped (exit {srv.exit_code}); served {srv.served}, errors {dict(srv.errors)}")
    return srv.exit_code


def main():
    ap = argparse.ArgumentParser(description="OpenAI-compatible transcription server (Whisper large-v3-turbo on Blackhole)")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--language", choices=LANGS, default="en", help="language when a request names none")
    ap.add_argument("--max-upload-mb", type=float, default=64.0)
    ap.add_argument("--max-queue", type=int, default=64, help="requests waiting for the device before 503")
    ap.add_argument("--min-seconds", type=float, default=0.1, help="shorter audio -> 400")
    ap.add_argument("--warmup-audio", help="also warm up on this audio file (twice per language)")
    ap.add_argument("--log-text", action="store_true", help="log file names and transcripts")
    args = ap.parse_args()
    if args.warmup_audio and not os.path.isfile(args.warmup_audio):
        ap.error(f"--warmup-audio: no such file {args.warmup_audio}")
    import sram_whisper  # noqa: F401  (ttnn / torch / transformers imported before the signal handlers are set)
    rc = asyncio.run(amain(args))
    sys.stdout.flush()
    sys.exit(rc)


if __name__ == "__main__":
    main()
