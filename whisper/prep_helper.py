"""Audio-prep helper of serve.py: decoding, gain normalisation and Silero VAD for the long path, in its own process and
Python environment (/opt/asr-prep/venv, tools/make_prep_env.sh, tools/requirements-prep.txt; never /opt/venv).

Started and owned by serve.py (one persistent process, warm across requests, several requests at once):
  <prep python> -I prep_helper.py --sock-fd N [--vad-threads 6] [--piece 1024] [--vad-model-dir D] --tag tt_asr_prep_helper
(--warmup is accepted and ignored: the parallel VAD is exact and has no warm-up.) Needs vad_exact.py and decode_fast.py
next to this file and the split Silero model (split_model.py, made by tools/make_prep_env.sh) in --vad-model-dir
(default <prep venv>/share/silero_split).
It exits when its stdin closes (the server ended), on {"op": "quit"}, or on SIGTERM.

Protocol. Control and results are JSON lines (server -> helper on stdin, helper -> server on stdout); file
descriptors travel over the SOCK_SEQPACKET socket --sock-fd (SCM_RIGHTS), each one sent right before the JSON line
that refers to it, both under one lock, so the order on the socket is the order of those lines. PCM and uploads are
memfd files (anonymous shared memory: the container's /dev/shm is 64 MB, too small for hours of PCM).
  -> {"op": "job", "id", "nbytes", "vad": bool, "threshold": 0.35, "agc": bool, "short_s": 30.0 | 0, "max_s",
      "min_s", "sequential": bool}           + fd: memfd holding the uploaded file
  -> {"op": "cancel", "id"}   {"op": "quit"}
  <- {"ev": "ready", ...versions}
  <- {"ev": "pcm", "id", "in_rate", "in_channels", "codec", "est_s"}   + fd: memfd of float32 16 kHz mono samples,
      written while decoding (it grows; samples [0, n) are valid once a later event says n or a region covers them)
  <- {"ev": "short", "id", "n", "decode_s"}   whole file <= short_s s: decoded, no VAD (utterance path)
  <- {"ev": "long", "id"}                     longer than short_s (or short_s 0): decoding goes on, VAD runs
  <- {"ev": "region", "id", "lo", "hi", "t", "speech"}  a final speech region (samples; hi exclusive), as soon as it is
      final; "speech" (streaming VAD only): its VAD spans [[raw_lo, raw_hi, pad_lo, pad_hi], ...] (raw speech before
      and after get_speech_timestamps' padding), used by the server's recovery options (longform.SeekerX)
  <- {"ev": "decoded", "id", "n", "decode_s", "t"}
  <- {"ev": "done", "id", "n_regions", "check", stats...}   VAD finished (all regions sent)
  <- {"ev": "error", "id", "status", "message"}
Times "t" are time.monotonic() (CLOCK_MONOTONIC, comparable with the server's).

Decoding: the samples of PyAV + its AudioResampler to float32 mono 16 kHz, produced
by decode_fast.py bit for bit (PCM WAV at 16 kHz without decoder or resampler; other PCM WAV through the resampler in
1-s frames; other formats PyAV, FLAC with frame threads, 16 kHz mono frames converted sample-wise, the rest resampled
in large frames, by default in a decoder process (--decode-proc), where decoding does not compete with the VAD
threads for the GIL; one warm decoder process is kept ready). Gain normalisation and VAD (defaults; _agc: 0.5 s moving RMS, target 0.05, gain
1..16; faster-whisper's Silero v6 with threshold 0.35 (request field vad_threshold), neg threshold threshold - 0.15,
min silence 160 ms, pad 400 ms, no max length; spans merged into regions when the gap < 2.0 s).
Streaming and parallel: decoding, gain normalisation (in 10 s chunks; cumulative sums carried exactly, so the output
equals the whole-array _agc bit for bit) and VAD run as a pipeline. Silero v6 is split (vad_exact.py, split_model.py)
into its per-window front end (reflect pad, STFT conv, four conv layers: no state, no op mixes windows) and its
recurrent part (LSTM along the window axis + output head). The front end runs on pieces of --piece windows in
--vad-threads threads (one 1-thread onnxruntime session each), in any order; one recurrent thread runs the LSTM over
the pieces' features in time order with h / c carried. The probabilities equal faster-whisper's single-model call
bit for bit (no warm-up, no approximation). The post-processing (faster-whisper's get_speech_timestamps state
machine, incremental) runs in the recurrent thread over the probabilities in time order, and a region is sent once
VAD has seen 5 s past its end. At the end get_speech_timestamps itself runs
over all probabilities: "check" = the sent regions equal its result (regions it has beyond the sent ones are sent
then). Job field "verify" (diagnostic) additionally runs faster-whisper's own model call on the whole gain-normalised
audio after the end and reports "probs_exact" (probabilities bit-identical) and "verify_regions" (its regions equal
the sent ones) in the done event. "sequential": diagnostic, faster-whisper's own model call (one session, 4 threads:
bit-identical to faster-whisper's 1-thread session on the files checked; batches of 10000 windows) on the whole-array
_agc after decoding, regions sent at the end.
"""
import argparse, json, mmap, os, signal, socket, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import av
import onnxruntime
from faster_whisper import vad as fw_vad
from faster_whisper.utils import get_assets_path
from faster_whisper.vad import VadOptions, get_speech_timestamps

sys.path.append(os.path.dirname(os.path.abspath(__file__)))     # -I leaves the script's directory out
import decode_fast  # noqa: E402
import vad_exact  # noqa: E402

SR = 16000
WINDOW, CONTEXT = 512, 64
MERGE_GAP = 2.0
FINAL_MARGIN = 5.0
MIN_SIL_MS, PAD_MS = 160, 400
AGC_CHUNK = 10 * SR
AGC_STEP = 1                    # gain chunks per pass of the producer loop (then pieces are started)
AGC_H = (SR // 2) // 2
MODEL_PATH = os.path.join(get_assets_path(), "silero_vad_v6.onnx")

OUT_LOCK = threading.Lock()
SOCK = None


def emit(obj, fd=None):
    line = (json.dumps(obj) + "\n").encode()
    with OUT_LOCK:
        if fd is not None:
            socket.send_fds(SOCK, [obj["ev"].encode()], [fd])
        sys.stdout.buffer.write(line)
        sys.stdout.buffer.flush()


def session(threads):
    o = onnxruntime.SessionOptions()
    o.inter_op_num_threads = 1
    o.intra_op_num_threads = threads
    o.enable_cpu_mem_arena = False
    o.log_severity_level = 4
    return onnxruntime.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"], sess_options=o)


# ---- gain normalisation (whole array) --------------------------------------------------------------------------------
def _moving_avg(x, win):
    n, h = len(x), win // 2
    c = np.empty(n + 1, np.float64)
    c[0] = 0.0
    np.cumsum(x, dtype=np.float64, out=c[1:])
    out = np.empty(n, np.float64)
    a, b = min(h, n), max(n - h, 0)
    if b > a:
        out[a:b] = (c[a + h:b + h] - c[a - h:b - h]) / (2 * h)
    for sl in (slice(0, a), slice(max(a, b), n)):
        i = np.arange(sl.start, sl.stop)
        lo, hi = np.clip(i - h, 0, n), np.clip(i + h, 0, n)
        out[sl] = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
    return out.astype(np.float32)


def _agc(audio, target_rms=0.05, max_gain=16.0, win=SR // 2):
    rms = np.sqrt(_moving_avg(audio * audio, win) + 1e-10)
    gain = _moving_avg(np.clip(target_rms / rms, 1.0, max_gain), win)
    return np.clip(audio * gain, -1.0, 1.0)


class _Override:
    """faster-whisper's get_speech_timestamps looks the model up at call time: probabilities per thread."""
    tls = threading.local()
    seq = None

    def __call__(self, audio, *a, **k):
        p = getattr(self.tls, "probs", None)
        if p is None:                                   # sequential mode: faster-whisper's own model call
            return fw_vad.SileroVADModel.__call__(self.seq, audio, *a, **k)
        assert len(p) * WINDOW == len(audio), "override probabilities do not match the audio"
        return p


OVR = _Override()
fw_vad.get_vad_model = lambda: OVR


def merge(spans, gap=MERGE_GAP):
    """padded spans (samples) -> regions [lo, hi] in samples (gap in seconds: merged when start - end < gap)."""
    out = []
    for s, e in spans:
        if out and s / SR - out[-1][1] / SR < gap:
            out[-1][1] = e
        else:
            out.append([s, e])
    return out


def pad_spans(raw, length, pad):
    """get_speech_timestamps' padding loop over raw speeches [[start, end]] for an audio of `length` samples."""
    sp = [dict(start=s, end=e) for s, e in raw]
    for i, speech in enumerate(sp):
        if i == 0:
            speech["start"] = int(max(0, speech["start"] - pad))
        if i != len(sp) - 1:
            silence_duration = sp[i + 1]["start"] - speech["end"]
            if silence_duration < 2 * pad:
                speech["end"] += int(silence_duration // 2)
                sp[i + 1]["start"] = int(max(0, sp[i + 1]["start"] - silence_duration // 2))
            else:
                speech["end"] = int(min(length, speech["end"] + pad))
                sp[i + 1]["start"] = int(max(0, sp[i + 1]["start"] - pad))
        else:
            speech["end"] = int(min(length, speech["end"] + pad))
    return [(s["start"], s["end"]) for s in sp]


class Scan:
    """get_speech_timestamps' loop, incremental (max_speech_duration_s = inf: its max-length branch never runs).
    Comparisons in float32 as numpy does them for float32 probabilities against Python floats."""

    def __init__(self, threshold):
        self.thr = np.float32(threshold)
        self.neg = np.float32(max(threshold - 0.15, 0.01))
        self.min_sil = SR * MIN_SIL_MS / 1000
        self.triggered, self.temp_end, self.start = False, 0, 0
        self.raw = []
        self.i = 0

    def feed(self, probs):
        ge, lt = probs >= self.thr, probs < self.neg
        trig, temp_end, start, raw, min_sil = self.triggered, self.temp_end, self.start, self.raw, self.min_sil
        i = self.i
        for g, l in zip(ge.tolist(), lt.tolist()):
            if g and temp_end:
                temp_end = 0
            if g and not trig:
                trig = True
                start = WINDOW * i
            elif l and trig:
                if not temp_end:
                    temp_end = WINDOW * i
                if not (WINDOW * i - temp_end < min_sil):
                    if temp_end - start > 0:
                        raw.append([start, temp_end])
                    temp_end = 0
                    trig = False
            i += 1
        self.triggered, self.temp_end, self.start, self.i = trig, temp_end, start, i

    def regions(self, length):
        """regions as if the audio ended at `length` samples (an open speech is closed there)."""
        return merge([p for _, p in self.spans(length)])

    def spans(self, length):
        """[(raw speech [start, end], padded span (start, end))] as if the audio ended at `length` samples"""
        raw = list(self.raw)
        if self.triggered and length - self.start > 0:
            raw.append([self.start, length])
        return list(zip(raw, pad_spans(raw, length, SR * PAD_MS / 1000)))


def speech_in(sp, lo, hi):
    """the region's VAD spans for the server's recovery options: [[raw_lo, raw_hi, pad_lo, pad_hi], ...]"""
    return [[int(r[0]), int(r[1]), int(p[0]), int(p[1])] for r, p in sp if p[0] >= lo and p[1] <= hi]


# ---- a job ------------------------------------------------------------------------------------------------------------
class Job:
    def __init__(self, h, msg, in_fd):
        self.h, self.id, self.in_fd = h, msg["id"], in_fd
        self.nbytes = int(msg["nbytes"])
        self.vad, self.agc_on = bool(msg.get("vad", True)), bool(msg.get("agc", True))
        self.threshold = float(msg.get("threshold", 0.35))
        self.short_s, self.max_s, self.min_s = float(msg.get("short_s", 0)), float(msg["max_s"]), float(msg.get("min_s", 0.1))
        self.sequential = bool(msg.get("sequential", False))
        self.dump = msg.get("dump")                      # diagnostic: <dump>.probs.npy and agc_sha in the done event
        self.verify = bool(msg.get("verify", False))     # diagnostic: faster-whisper's own call afterwards
        self.cancelled = False
        self.cv = threading.Condition()
        self.n_dec, self.final, self.failed = 0, False, False
        self.pcm_fd, self.cap, self.maps = None, 0, []
        self.t0 = time.monotonic()
        self.stats = dict(agc_cpu_s=0.0, vad_cpu_s=0.0, rnn_cpu_s=0.0, scan_cpu_s=0.0, pieces=0)

    # ---- PCM file -----------------------------------------------------------------------------------------------
    def _grow(self, need):
        cap = max(need, int(self.cap * 1.5) + 60 * SR)
        os.ftruncate(self.pcm_fd, cap * 4)
        self.cap = cap
        self.maps.append(mmap.mmap(self.pcm_fd, cap * 4, prot=mmap.PROT_READ))

    def x(self, a, b):
        """decoded samples [a, b) (a view; b <= n_dec)"""
        return np.frombuffer(self.maps[-1], np.float32, count=b - a, offset=a * 4)

    def fail(self, status, message):
        with self.cv:
            if self.failed or self.cancelled:
                return
            self.failed = True
            self.cv.notify_all()
        emit(dict(ev="error", id=self.id, status=status, message=message))

    # ---- decoding (job thread) ----------------------------------------------------------------------------------
    def run(self):
        try:
            self._decode()
        except Exception as e:  # noqa
            self.fail(500, f"prep helper: {type(e).__name__}: {str(e)[:200]}")
        finally:
            with self.cv:
                self.final = True
                self.cv.notify_all()
            try:
                os.close(self.in_fd)
            except OSError:
                pass

    def _decode(self):
        f = os.fdopen(os.dup(self.in_fd), "rb")
        f.seek(0)
        try:
            try:
                src = decode_fast.open_source(f, threads=self.h.dec_threads, proc=self.h.dec_proc)
            except Exception as e:  # noqa
                return self.fail(415, f"could not decode the audio file: {str(e)[:160]}")
            try:
                meta = src.meta
                est = meta["est_s"]
                if est is not None and est > self.max_s * 1.01 + 1:
                    return self.fail(413, f"audio longer than the limit of {self.max_s:.1f} s ({est:.1f} s)")
                self.pcm_fd = os.memfd_create(f"asr-pcm-{self.id}", os.MFD_CLOEXEC)
                self._grow(int(min(est or 600, self.max_s) * SR * 1.02) + 2 * SR)
                emit(dict(ev="pcm", id=self.id, in_rate=meta["in_rate"], in_channels=meta["in_channels"],
                          codec=meta["codec"], est_s=est), fd=self.pcm_fd)
                self.stats["decode_path"] = meta["path"]
                routed = self.short_s <= 0
                if routed:
                    emit(dict(ev="long", id=self.id))
                    self._start_vad()
                lim = int(self.max_s * SR)

                def flush(a):
                    if not np.isfinite(a).all():
                        raise ValueError("nonfinite")
                    n0 = self.n_dec
                    if n0 + len(a) > lim:
                        raise OverflowError
                    if n0 + len(a) > self.cap:
                        self._grow(n0 + len(a))
                    os.pwrite(self.pcm_fd, a.tobytes(), n0 * 4)
                    with self.cv:
                        self.n_dec = n0 + len(a)
                        self.cv.notify_all()
                try:
                    for a in src.chunks():
                        if self.cancelled or self.failed:
                            return
                        # a chunk can be up to 30 s: write it in pieces so that the routing decision and the VAD
                        # see the samples at the old granularity (1 s) where it matters (the first seconds)
                        k = 0
                        while k < len(a):
                            step = SR if self.n_dec < 60 * SR else 10 * SR
                            flush(a[k:k + step])
                            k += step
                            if not routed and self.n_dec > self.short_s * SR:
                                routed = True
                                emit(dict(ev="long", id=self.id))
                                self._start_vad()
                    self.stats["decode_frames"] = meta.get("frames")
                except OverflowError:
                    return self.fail(413, f"audio longer than the limit of {self.max_s:.1f} s")
                except ValueError as e:
                    if str(e) == "nonfinite":
                        return self.fail(400, "the audio contains non-finite samples")
                    return self.fail(415, f"could not decode the audio file: {str(e)[:160]}")
                except av.error.FFmpegError as e:
                    return self.fail(415, f"could not decode the audio file: {str(e)[:160]}")
            finally:
                src.close()
        finally:
            f.close()
        n, dt = self.n_dec, time.monotonic() - self.t0
        if n == 0:
            return self.fail(400, "the audio has no samples")
        if n / SR < self.min_s:
            return self.fail(400, f"audio too short ({n / SR:.3f} s; the minimum is {self.min_s:g} s)")
        if not routed:                                   # whole file <= short_s: the utterance path takes it
            emit(dict(ev="short", id=self.id, n=n, decode_s=dt))
            return
        emit(dict(ev="decoded", id=self.id, n=n, decode_s=dt, t=time.monotonic()))

    def _start_vad(self):
        target = self._vad_seq if self.sequential else self._vad if self.vad else self._novad
        threading.Thread(target=self._guarded(target), daemon=True, name=f"vad-{self.id}").start()

    def _guarded(self, fn):
        def run():
            try:
                fn()
            except Exception as e:  # noqa
                import traceback
                traceback.print_exc(file=sys.stderr)
                self.fail(500, f"prep helper VAD: {type(e).__name__}: {str(e)[:200]}")
        return run

    def _wait_final(self):
        with self.cv:
            while not (self.final or self.cancelled or self.failed):
                self.cv.wait()
        return not (self.cancelled or self.failed)

    def _novad(self):
        """vad_filter=false: one region over the whole file (method A), sent once decoding is done."""
        if not self._wait_final():
            return
        t = time.monotonic()
        emit(dict(ev="region", id=self.id, lo=0, hi=self.n_dec, t=t))
        emit(dict(ev="done", id=self.id, n_regions=1, check=None, t_first=t, t_last=t, t_done=t, **self.stats))

    def _vad_seq(self):
        if not self._wait_final():
            return
        t0, c0 = time.monotonic(), time.thread_time()
        x = np.array(self.x(0, self.n_dec))
        y = _agc(x) if self.agc_on else x
        t1 = time.thread_time()
        OVR.tls.probs = None
        spans = get_speech_timestamps(y, VadOptions(threshold=self.threshold, min_silence_duration_ms=MIN_SIL_MS,
                                                    speech_pad_ms=PAD_MS, max_speech_duration_s=float("inf")))
        regs = merge([(s["start"], s["end"]) for s in spans])
        if self.dump:
            np.save(self.dump + ".probs.npy", np.asarray(fw_vad.SileroVADModel.__call__(
                OVR.seq, np.pad(y, (0, WINDOW - len(y) % WINDOW)))).reshape(-1))
            import hashlib
            self.stats["agc_sha"] = hashlib.sha256(np.ascontiguousarray(y, np.float32).tobytes()).hexdigest()
        t = time.monotonic()
        for lo, hi in regs:
            emit(dict(ev="region", id=self.id, lo=lo, hi=hi, t=t))
        self.stats.update(agc_cpu_s=t1 - c0, vad_cpu_s=time.thread_time() - t1, vad_wall_s=t - t0)
        emit(dict(ev="done", id=self.id, n_regions=len(regs), check=None, t_first=t, t_last=t, t_done=t, **self.stats))

    # ---- streaming VAD ------------------------------------------------------------------------------------------
    def _vad(self):
        h = self.h
        P = h.piece
        H = AGC_H
        # gain-normalised samples by chunk (AGC_CHUNK), produced in order; older chunks dropped once no piece needs them
        g_out, c1, c2 = {}, {}, {}
        state = dict(c1_last=0.0, c2_last=0.0, c1_n=0, c2_n=0, m1_n=0, out_n=0)
        pieces = {}                                       # j -> dict(feat=front output or None, k=first window, done)
        coll = dict(j=0, probs=[], sent=[], first=None, last=None)
        info = dict(n_w=None)                             # total windows, once decoding and gain are complete
        scan = Scan(self.threshold)
        rnn_cv = threading.Condition()                    # pieces / n_pieces / stats; the rnn thread waits on it
        lock = rnn_cv
        agc_cv = threading.Condition()                    # gain output progress
        done_ev = threading.Event()
        n_pieces = [None]
        started = [0]

        def cget(store, a, b):
            """values [a, b) of a cumulative-sum store (index p = sum of the first p samples; p = 0 -> 0.0)."""
            out = np.empty(b - a, np.float64)
            p = a
            while p < b:
                if p == 0:
                    out[0] = 0.0
                    p += 1
                    continue
                q, off = (p - 1) // AGC_CHUNK, (p - 1) % AGC_CHUNK
                arr = store[q]
                k = min(len(arr) - off, b - p)
                out[p - a:p - a + k] = arr[off:off + k]
                p += k
            return out

        def cum_append(store, key, vals):
            """append the next chunk of sequential float64 cumulative sums (exactly np.cumsum over the whole)."""
            t = np.empty(len(vals) + 1, np.float64)
            t[0] = state[key + "_last"]
            t[1:] = vals
            np.cumsum(t, out=t)
            store[state[key + "_n"] // AGC_CHUNK] = t[1:]
            state[key + "_last"] = float(t[-1])
            state[key + "_n"] += len(vals)

        def mavg(store, s, e, n):
            """_moving_avg's output [s, e) from the cumulative sums (n = total length, known when needed)."""
            out = np.empty(e - s, np.float64)
            a0, b0 = (min(H, n), max(n - H, 0)) if n is not None else (H, None)
            i0, i1 = max(s, a0), (e if b0 is None else min(e, b0))
            interior = b0 is None or b0 > a0
            if interior and i1 > i0:
                out[i0 - s:i1 - s] = (cget(store, i0 + H, i1 + H) - cget(store, i0 - H, i1 - H)) / (2 * H)
            else:
                i0 = i1 = s
            edge = [k for k in (range(s, min(e, i0)), range(max(s, i1), e)) if len(k)]
            for r in edge:
                i = np.arange(r.start, r.stop)
                lo, hi = np.clip(i - H, 0, n), np.clip(i + H, 0, n)
                cl = cget(store, int(lo.min()), int(hi.max()) + 1)
                base = int(lo.min())
                out[r.start - s:r.stop - s] = (cl[hi - base] - cl[lo - base]) / np.maximum(hi - lo, 1)
            return out.astype(np.float32)

        def agc_avail():
            return state["out_n"]

        def gget(a, b):
            """gain-normalised samples [a, b) (zeros outside [0, n))."""
            out = np.zeros(b - a, np.float32)
            lo, hi = max(a, 0), min(b, state["out_n"])
            p = lo
            while p < hi:
                q, off = p // AGC_CHUNK, p % AGC_CHUNK
                arr = g_out[q]
                k = min(len(arr) - off, hi - p)
                out[p - a:p - a + k] = arr[off:off + k]
                p += k
            return out

        def rows(w0, w1, n_total_w):
            x = gget(w0 * WINDOW - CONTEXT, w1 * WINDOW)
            r = np.empty((w1 - w0, WINDOW + CONTEXT), np.float32)
            body = x[CONTEXT:].reshape(-1, WINDOW)
            r[:, CONTEXT:] = body
            r[1:, :CONTEXT] = body[:-1, -CONTEXT:]
            r[0, :CONTEXT] = x[:CONTEXT] if w0 > 0 else 0.0
            if n_total_w is not None and w1 == n_total_w:   # faster-whisper zeroes the last window's last 64 samples
                r[-1, -CONTEXT:] = 0.0
            return r

        def run_piece(j, w0, w1, nw):
            """the stateless front end over windows [w0, w1) (any thread, any order): features for the rnn thread."""
            if self.cancelled or self.failed:
                return
            c0 = time.thread_time()
            feat = h.model.front(rows(w0, w1, nw))
            dt = time.thread_time() - c0
            with rnn_cv:
                self.stats["vad_cpu_s"] += dt
                pc = pieces[j]
                pc["feat"], pc["done"] = feat, True
                rnn_cv.notify_all()

        def rnn_loop():
            """the recurrent part in time order (h / c carried), then the incremental post-processing and the regions."""
            rec = h.model.recurrent()
            while True:
                with rnn_cv:
                    while True:
                        if self.cancelled or self.failed:
                            return
                        pc = pieces.get(coll["j"])
                        if pc is not None and pc["feat"] is not None:
                            feat, pc["feat"] = pc["feat"], None
                            break
                        if n_pieces[0] is not None and coll["j"] >= n_pieces[0]:
                            feat = None
                            break
                        rnn_cv.wait(0.5)
                if feat is None:
                    break
                c0 = time.thread_time()
                p = rec.feed(feat)
                c1 = time.thread_time()
                coll["probs"].append(p)
                scan.feed(p)
                with rnn_cv:
                    del pieces[coll["j"]]
                    coll["j"] += 1
                    fin = n_pieces[0] is not None and coll["j"] >= n_pieces[0]
                if not fin and not (self.cancelled or self.failed):
                    seen = scan.i * WINDOW
                    sp = scan.spans(seen - 1)
                    regs = merge([q for _, q in sp])
                    for lo, hi in regs[len(coll["sent"]):]:
                        if hi / SR > seen / SR - FINAL_MARGIN:
                            break
                        send(lo, hi, speech_in(sp, lo, hi))
                self.stats["rnn_cpu_s"] += c1 - c0
                self.stats["scan_cpu_s"] += time.thread_time() - c1
            done_ev.set()

        def send(lo, hi, speech=None):
            t = time.monotonic()
            coll["sent"].append([lo, hi])
            if coll["first"] is None:
                coll["first"] = t
            coll["last"] = t
            ev = dict(ev="region", id=self.id, lo=int(lo), hi=int(hi), t=t)
            if speech is not None:
                ev["speech"] = speech
            emit(ev)

        # producer: gain normalisation in chunks as decoding goes on; a piece is started once all its samples are
        # gain-normalised (a piece that ends before the decoded samples cannot hold the last window: n_w > nd // 512)
        def start_pieces():
            while True:
                j = started[0]
                w0 = j * P
                nw = info["n_w"]
                if nw is not None:
                    if w0 >= nw:
                        with rnn_cv:
                            n_pieces[0] = j
                            rnn_cv.notify_all()
                        break
                    w1 = min(w0 + P, nw)
                else:
                    w1 = w0 + P
                    if w1 * WINDOW > state["out_n"]:
                        break
                with rnn_cv:
                    pieces[j] = dict(feat=None, k=w0, done=False)
                    self.stats["pieces"] += 1
                started[0] += 1
                h.pool.submit(self._guarded(lambda j=j, w0=w0, w1=w1, nw=nw: run_piece(j, w0, w1, nw)))

        threading.Thread(target=self._guarded(rnn_loop), daemon=True, name=f"vadrnn-{self.id}").start()
        while True:
            with self.cv:
                while not (self.final or self.cancelled or self.failed or
                           self.n_dec - state["c1_n" if self.agc_on else "out_n"] >= AGC_CHUNK):
                    self.cv.wait()
                if self.cancelled or self.failed:
                    return
                final, nd = self.final, self.n_dec
            c0 = time.thread_time()
            n = nd if final else None
            if not self.agc_on:
                # VAD on the raw samples: chunks are copies of the decoded samples
                o_cap = state["out_n"] + AGC_STEP * AGC_CHUNK
                while state["out_n"] + (AGC_CHUNK if not final else 1) <= nd and state["out_n"] < o_cap:
                    s = state["out_n"]
                    e = min(s + AGC_CHUNK, nd)
                    g_out[s // AGC_CHUNK] = np.array(self.x(s, e))
                    state["out_n"] = e
            else:
                # 1. cumulative sums of x*x up to the decoded samples (whole chunks unless final); at most AGC_STEP
                # chunks per pass, so that pieces start while decoding is far ahead (fast WAV path: the whole file is
                # decoded in 0.2 s, and one pass over all of it would hold back every piece for about a second)
                c1_cap = state["c1_n"] + AGC_STEP * AGC_CHUNK
                while state["c1_n"] + (AGC_CHUNK if not final else 1) <= nd and state["c1_n"] < c1_cap:
                    s = state["c1_n"]
                    e = min(s + AGC_CHUNK, nd)
                    xs = self.x(s, e)
                    cum_append(c1, "c1", (xs * xs).astype(np.float64))
                # 2. gains for chunks whose moving average is computable (needs c1 up to min(i + H, n))
                while True:
                    s = state["m1_n"]
                    e = min(s + AGC_CHUNK, nd)
                    if s >= nd or not (final and state["c1_n"] == nd or e + H <= state["c1_n"]):
                        break
                    m = mavg(c1, s, e, n)
                    rms = np.sqrt(m + 1e-10)
                    g = np.clip(0.05 / rms, 1.0, 16.0)
                    cum_append(c2, "c2", g.astype(np.float64))
                    state["m1_n"] = e
                # 3. output for chunks whose second moving average is computable
                while True:
                    s = state["out_n"]
                    e = min(s + AGC_CHUNK, nd)
                    if s >= nd or not (final and state["c2_n"] == nd or e + H <= state["c2_n"]):
                        break
                    gain = mavg(c2, s, e, n)
                    g_out[s // AGC_CHUNK] = np.clip(self.x(s, e) * gain, -1.0, 1.0)
                    state["out_n"] = e
                # drop the cumulative sums no later step reads (moving averages reach back H samples)
                for st, k in ((c1, "m1_n"), (c2, "out_n")):
                    lo_q = (state[k] - H - 1) // AGC_CHUNK - 1
                    for q in [q for q in st if q < lo_q]:
                        del st[q]
            # drop gain-normalised chunks below what any running or later piece still reads
            with lock:
                ks = [pc["k"] for jj, pc in pieces.items() if not pc["done"]]
                j = started[0]
                ks.append(j * P)
                need = min(ks) * WINDOW - CONTEXT
            for q in [q for q in list(g_out) if (q + 1) * AGC_CHUNK <= need and not (self.dump or self.verify)]:
                del g_out[q]
            self.stats["agc_cpu_s"] += time.thread_time() - c0
            fin = final and state["out_n"] == nd
            with agc_cv:
                if fin:
                    info["n_w"] = (nd + WINDOW - nd % WINDOW) // WINDOW
                agc_cv.notify_all()
            start_pieces()
            if fin:
                break
        while not done_ev.wait(0.5):
            if self.cancelled or self.failed:
                return
        if self.cancelled or self.failed:
            return
        # the whole result by faster-whisper's get_speech_timestamps itself; send what streaming did not send yet
        c0 = time.thread_time()
        probs = np.concatenate(coll["probs"]) if coll["probs"] else np.zeros(0, np.float32)
        OVR.tls.probs = probs
        try:
            spans = get_speech_timestamps(np.zeros(nd, np.float32), VadOptions(
                threshold=self.threshold, min_silence_duration_ms=MIN_SIL_MS, speech_pad_ms=PAD_MS,
                max_speech_duration_s=float("inf")))
        finally:
            OVR.tls.probs = None
        regs = merge([(s["start"], s["end"]) for s in spans])
        if self.dump:
            np.save(self.dump + ".probs.npy", probs)
            import hashlib
            self.stats["agc_sha"] = hashlib.sha256(gget(0, nd).tobytes()).hexdigest()
        sp = scan.spans(nd)
        sp_ok = merge([p for _, p in sp]) == [list(r) for r in regs]     # (else the late regions go without speech)
        with lock:
            sent = [list(r) for r in coll["sent"]]
            check = sent == [list(r) for r in regs[:len(sent)]]
            for lo, hi in regs[len(sent):]:
                send(lo, hi, speech_in(sp, lo, hi) if sp_ok else None)
        self.stats["check_cpu_s"] = time.thread_time() - c0
        if self.verify:                                  # diagnostic: faster-whisper's own call, same samples
            y = gget(0, nd)
            ref = np.asarray(fw_vad.SileroVADModel.__call__(OVR.seq, np.pad(y, (0, WINDOW - nd % WINDOW)))).reshape(-1)
            OVR.tls.probs = ref
            try:
                rs = get_speech_timestamps(np.zeros(nd, np.float32), VadOptions(
                    threshold=self.threshold, min_silence_duration_ms=MIN_SIL_MS, speech_pad_ms=PAD_MS,
                    max_speech_duration_s=float("inf")))
            finally:
                OVR.tls.probs = None
            self.stats["probs_exact"] = bool(len(ref) == len(probs) and (ref == probs).all())
            self.stats["probs_max_abs"] = float(np.abs(ref - probs).max()) if len(ref) == len(probs) else None
            self.stats["verify_regions"] = merge([(x["start"], x["end"]) for x in rs]) == [list(r) for r in coll["sent"]]
        if not check:
            print(f"prep_helper: job {self.id}: streamed regions differ from the full result", file=sys.stderr, flush=True)
        emit(dict(ev="done", id=self.id, n_regions=len(regs), check=check, t_first=coll["first"], t_last=coll["last"],
                  t_done=time.monotonic(), n_sent_streaming=len(sent), **self.stats))


class Helper:
    def __init__(self, a):
        self.piece, self.dec_threads, self.dec_proc = a.piece, a.decode_threads, a.decode_proc == "on"
        if self.dec_proc:
            decode_fast.TAG = a.tag
            decode_fast.prestart()
        self.model = vad_exact.SplitSilero(a.vad_model_dir)
        import hashlib
        src_sha = hashlib.sha256(open(MODEL_PATH, "rb").read()).hexdigest()
        if self.model.info.get("source_sha256") != src_sha:     # split from another model file: refuse to start
            raise SystemExit(f"prep_helper: the split Silero model in {a.vad_model_dir or vad_exact.DEFAULT_DIR} was not "
                             f"made from {MODEL_PATH}; run split_model.py again")
        self.pool = ThreadPoolExecutor(max_workers=a.vad_threads, thread_name_prefix="vad")
        self.jobs = {}
        OVR.seq = type("Seq", (), {})()
        OVR.seq.session = session(4)

    def serve(self):
        emit(dict(ev="ready", pid=os.getpid(), av=av.__version__, onnxruntime=onnxruntime.__version__,
                  numpy=np.__version__, piece=self.piece, warmup=0, threads=self.pool._max_workers, vad="split", decode_proc=self.dec_proc,
                  split_sha256=[self.model.info.get("front_sha256"), self.model.info.get("rnn_sha256")]))
        for line in sys.stdin.buffer:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            op = msg.get("op")
            if op == "quit":
                break
            if op == "job":
                _, fds, _, _ = socket.recv_fds(SOCK, 64, 1)
                j = Job(self, msg, fds[0])
                self.jobs[j.id] = j
                threading.Thread(target=self._run, args=(j,), daemon=True, name=f"job-{j.id}").start()
            elif op == "cancel":
                j = self.jobs.get(msg.get("id"))
                if j is not None:
                    with j.cv:
                        j.cancelled = True
                        j.cv.notify_all()

    def _run(self, j):
        j.run()
        # the job object (and its PCM mapping) is released when its VAD has ended too
        def reap():
            while True:
                time.sleep(1.0)
                if j.cancelled or j.failed or not any(t.name == f"vad-{j.id}" for t in threading.enumerate()):
                    break
            self.jobs.pop(j.id, None)
            if j.pcm_fd is not None:
                for m in j.maps:
                    try:
                        m.close()
                    except BufferError:
                        pass
                os.close(j.pcm_fd)
        threading.Thread(target=reap, daemon=True).start()


def main():
    global SOCK
    ap = argparse.ArgumentParser()
    ap.add_argument("--sock-fd", type=int, required=True)
    ap.add_argument("--vad-threads", type=int, default=6)
    ap.add_argument("--piece", type=int, default=1024, help="windows (512 samples) per VAD front-end piece")
    ap.add_argument("--warmup", type=int, default=0, help="ignored (the parallel VAD is exact; kept for old callers)")
    ap.add_argument("--vad-model-dir", default=None, help="split Silero model (default <sys.prefix>/share/silero_split)")
    ap.add_argument("--decode-threads", type=int, default=4, help="FLAC frame threads")
    ap.add_argument("--decode-proc", choices=("on", "off"), default="on",
                    help="decode streams that need the resampler (other rates, stereo) in a decoder process")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    SOCK = socket.socket(fileno=a.sock_fd)
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    Helper(a).serve()
    os._exit(0)


if __name__ == "__main__":
    main()
