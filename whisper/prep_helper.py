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
      "grow": true: the upload is still arriving (speculative job): only "nbytes" bytes are valid so far, more are
      announced by "data" lines, the end by "end"; see "Growing input" below
  -> {"op": "data", "id", "nbytes"}   {"op": "end", "id", "nbytes"}   (grow jobs: valid bytes so far / final size)
  -> {"op": "cancel", "id"}   {"op": "quit"}
  -> {"op": "vad", "id", "n", "threshold", "agc"}   + fd: memfd holding n float32 16 kHz mono samples (an utterance
      the server's card is decoding now): the long path's VAD rule on them, see "Utterance VAD" below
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
  <- {"ev": "verified", "id", "t"}           grow job: the complete upload decodes exactly as streamed
  <- {"ev": "spec_fail", "id", "reason"}     grow job: not exact (or an error before the upload was complete and
      verified); the job has stopped and the server decodes the complete upload with a new job
  <- {"ev": "vad", "id", "regions", "speech_s", "max_prob", "ms", "error"}   utterance VAD result: the number of
      speech regions (0 = no speech), their total length, the highest probability, the helper's wall ms; "error" (a
      string) instead when it failed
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

Growing input ("grow" jobs, serve.py --stream-upload): the decoder reads the upload memfd only below the announced
size and blocks (does not fail) when it is ahead of the upload. Decoded this way: PCM WAV on decode_fast's "pcm16k" /
"pcm" paths (decode_fast.GrowSource: the header read provisionally, samples converted as the bytes arrive; at the end
the complete file is opened as for any job (decode_fast.probe_wav) and must give the same path, header, data offset and
sample count and pass the duration check), and Ogg Opus (decode_fast.GrowOgg: FFmpeg reads the memfd as a stream in a
decoder process; at the end every byte must have been a valid page of the one Opus stream and the complete file,
opened as for any job, must give the same rate / channels / codec and pass the duration check). Then "verified"
follows and the job goes on exactly as one submitted with the complete file. Anything else (another format, a
mismatch, any error before "verified") ends the job with "spec_fail" instead of an error.
Mono Ogg Opus is decoded in parallel pieces (decode_fast.OpusPar, --opus-workers worker processes; same samples).

Utterance VAD ("vad" op, serve.py's utterance path): the long path's rule on the given samples, computed while the
card decodes them: gain normalisation (whole-array _agc, which the streaming chunks equal bit for bit; computed by
AgcBuf into per-thread buffers, bit-identical) when "agc",
Silero v6 probabilities (the split model: front end in pieces of UTT_PIECE windows in its own pool of
--utt-vad-threads threads, so that a long job's VAD pieces do not queue in front of it; recurrent part once in
order; the probabilities equal faster-whisper's model call bit for bit whatever the piece size), faster-whisper's
get_speech_timestamps with the request's threshold, min silence 160 ms, pad 400 ms, merged as the long path merges.
The answer is only the region count (and diagnostics); the samples are not changed or sent back.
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
OPUS_WORKERS = 4                # decode_fast.OpusPar worker processes per mono Ogg Opus job
AGC_STEP = 1                    # gain chunks per pass of the producer loop (then pieces are started)
AGC_H = (SR // 2) // 2
UTT_PIECE = 64                  # windows per front-end piece of the utterance VAD (the probabilities do not depend on it)
UTT_MAX = 30 * SR + SR          # utterance VAD: gain buffers sized for this many samples (longer input: grown)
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


def pwrite_all(fd, b, off):
    """all of b at offset off (os.pwrite may write less than asked: the rest is written again; nothing written is an
    error, never a silently shorter write)"""
    mv, p = memoryview(b).cast("B"), 0
    while p < len(mv):
        k = os.pwrite(fd, mv[p:], off + p)
        if k <= 0:
            raise OSError(f"short write to the PCM file ({p} of {len(mv)} bytes)")
        p += k


# ---- gain normalisation (whole array) --------------------------------------------------------------------------------
def limit(a):
    """the decoded samples limited to full scale [-1, 1] (before anything uses them; a decoder can overshoot, e.g.
    FFmpeg's Opus decoder by 2,000 x in a burst): (array, number of samples changed). Finite input."""
    if not len(a) or (a.max() <= 1.0 and a.min() >= -1.0):
        return a, 0
    k = int(np.count_nonzero(a > 1.0)) + int(np.count_nonzero(a < -1.0))
    return np.clip(a, -1.0, 1.0), k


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


class AgcBuf:
    """_agc for utterances (<= UTT_MAX samples) into buffers kept by the calling thread: the same operations in the same
    order and dtypes as _agc / _moving_avg (bit-identical output, checked), without the
    per-call allocation of about 20 MB. With the allocations, the page faults of those fresh pages made _agc of 30 s take
    about 15 ms in the helper instead of about 6 (2026-12-15; malloc thresholds removed it too).
    The result is a view into the buffers: valid until this thread calls it again."""
    tls = threading.local()

    def __init__(self, n):
        self.cap = n
        self.c = np.empty(n + 1, np.float64)
        self.o64 = np.empty(n, np.float64)
        self.f = [np.empty(n, np.float32) for _ in range(4)]

    @classmethod
    def agc(cls, audio, target_rms=0.05, max_gain=16.0, win=SR // 2):
        n = len(audio)
        b = getattr(cls.tls, "buf", None)
        if b is None or b.cap < n:
            b = cls.tls.buf = cls(max(n, UTT_MAX))
        f0, f1, f2, f3 = (x[:n] for x in b.f)
        np.multiply(audio, audio, out=f0)
        b.mavg(f0, win, f1)                              # _moving_avg(audio * audio, win)
        np.add(f1, 1e-10, out=f1)
        np.sqrt(f1, out=f1)                              # rms
        np.divide(target_rms, f1, out=f1)
        np.clip(f1, 1.0, max_gain, out=f1)
        b.mavg(f1, win, f2)                              # gain
        np.multiply(audio, f2, out=f3)
        np.clip(f3, -1.0, 1.0, out=f3)
        return f3

    def mavg(self, x, win, out32):
        """_moving_avg(x, win) into out32"""
        n, h = len(x), win // 2
        c = self.c[:n + 1]
        c[0] = 0.0
        np.cumsum(x, dtype=np.float64, out=c[1:])
        out = self.o64[:n]
        a, b = min(h, n), max(n - h, 0)
        if b > a:
            np.subtract(c[a + h:b + h], c[a - h:b - h], out=out[a:b])
            np.divide(out[a:b], 2 * h, out=out[a:b])
        for sl in (slice(0, a), slice(max(a, b), n)):
            i = np.arange(sl.start, sl.stop)
            lo, hi = np.clip(i - h, 0, n), np.clip(i + h, 0, n)
            out[sl] = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
        out32[:] = out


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


# ---- utterance VAD -----------------------------------------------------------------------------------------------------
def utt_vad(h, msg, fd):
    """the "vad" op (a thread of Helper.utt_req): the long path's VAD rule on an utterance; emits one "vad" event."""
    t0 = time.monotonic()
    ev = dict(ev="vad", id=msg.get("id"))
    try:
        try:
            n = int(msg["n"])
            x = np.frombuffer(os.pread(fd, n * 4, 0), np.float32)
        finally:
            os.close(fd)
        if len(x) != n or n == 0:
            raise ValueError(f"expected {n} samples, got {len(x)}")
        thr = float(msg.get("threshold", 0.35))
        y = AgcBuf.agc(x) if msg.get("agc", True) else x
        t1 = time.monotonic()
        n_w = vad_exact.n_windows(n)
        get = vad_exact.array_getter(y)
        futs = [h.utt_pool.submit(lambda a=a, b=min(a + UTT_PIECE, n_w): h.model.front(vad_exact.make_rows(get, a, b, n_w)))
                for a in range(0, n_w, UTT_PIECE)]
        rec = h.rnn_get()
        try:
            probs = np.concatenate([rec.feed(f.result()) for f in futs])
        finally:
            h.rnn_put(rec)
        t2 = time.monotonic()
        OVR.tls.probs = probs
        try:
            spans = get_speech_timestamps(np.zeros(n, np.float32), VadOptions(
                threshold=thr, min_silence_duration_ms=MIN_SIL_MS, speech_pad_ms=PAD_MS, max_speech_duration_s=float("inf")))
        finally:
            OVR.tls.probs = None
        regs = merge([(sp["start"], sp["end"]) for sp in spans])
        ev.update(regions=len(regs), speech_s=round(sum(hi - lo for lo, hi in regs) / SR, 3),
                  max_prob=round(float(probs.max()), 4) if len(probs) else 0.0,
                  agc_ms=round((t1 - t0) * 1e3, 3), probs_ms=round((t2 - t1) * 1e3, 3))
    except Exception as e:  # noqa  (the server fails open)
        ev["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    ev["ms"] = round((time.monotonic() - t0) * 1e3, 3)
    emit(ev)


# ---- a job ------------------------------------------------------------------------------------------------------------
class _Stop(Exception):
    """a grow job's input wait ended by cancel / failure"""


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
        self.grow = bool(msg.get("grow", False))         # the upload is still arriving (speculative)
        self.in_avail, self.in_eof = self.nbytes, not self.grow
        self.verified = not self.grow
        self.cv = threading.Condition()
        self.n_dec, self.final, self.failed = 0, False, False
        self.clipped = 0                                 # samples limited to full scale
        self.pcm_fd, self.cap, self.maps = None, 0, []
        self.t0 = time.monotonic()
        self.stats = dict(agc_cpu_s=0.0, vad_cpu_s=0.0, rnn_cpu_s=0.0, scan_cpu_s=0.0, pieces=0)

    # ---- PCM file -----------------------------------------------------------------------------------------------
    def _grow(self, need):
        # (never beyond what the length limit can need: more samples than max_s end the job, 413)
        cap = max(need, min(int(self.cap * 1.5) + 60 * SR, int(self.max_s * SR * 1.02) + 2 * SR))
        os.ftruncate(self.pcm_fd, cap * 4)
        self.cap = cap
        self.maps.append(mmap.mmap(self.pcm_fd, cap * 4, prot=mmap.PROT_READ))

    def x(self, a, b):
        """decoded samples [a, b) (a view; b <= n_dec)"""
        return np.frombuffer(self.maps[-1], np.float32, count=b - a, offset=a * 4)

    def fail(self, status, message):
        if not self.verified:                            # grow job: the server decides with the complete upload
            return self.spec_fail(f"error {status}")
        with self.cv:
            if self.failed or self.cancelled:
                return
            self.failed = True
            self.cv.notify_all()
        emit(dict(ev="error", id=self.id, status=status, message=message))

    def spec_fail(self, reason):
        with self.cv:
            if self.failed or self.cancelled:
                return
            self.failed = True
            self.cv.notify_all()
        emit(dict(ev="spec_fail", id=self.id, reason=reason))

    # ---- growing input (grow jobs) ------------------------------------------------------------------------------
    def feed(self, nbytes, end):
        with self.cv:
            self.in_avail = max(self.in_avail, nbytes)
            if end:
                self.in_avail, self.in_eof = nbytes, True
            self.cv.notify_all()

    def wait(self, off):
        """valid input bytes once `off` bytes are valid or the input is complete (blocks; _Stop on cancel / failure)"""
        with self.cv:
            while self.in_avail < off and not self.in_eof and not (self.cancelled or self.failed):
                self.cv.wait()
            if self.cancelled or self.failed:
                raise _Stop
            return self.in_avail

    def read_at(self, off, n):
        end = min(off + n, self.wait(off + n))
        out, p = [], off
        while p < end:
            b = os.pread(self.in_fd, end - p, p)
            if not b:
                raise _Stop                              # (the memfd never shrinks)
            out.append(b)
            p += len(b)
        return b"".join(out)

    def abort(self):
        """(the helper's input thread, after cancelled was set) end a decoder process the job thread may be blocked on"""
        src = getattr(self, "src", None)
        if src is not None:
            src.abort()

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
        if self.grow and self.short_s > 0:               # (the server speculates only on the long route)
            return self.spec_fail("params")
        # an open file description of its own: the server and other jobs (a speculative one and the job that replaces
        # it) share the memfd, and the decoders seek
        f = open(f"/proc/self/fd/{self.in_fd}", "rb")
        try:
            try:
                if self.grow:
                    try:
                        src = decode_fast.GrowSource(self)
                    except decode_fast.NotStreamable:
                        if not self.h.dec_proc:
                            raise
                        # Ogg Opus: read as a stream by a decoder process (decode_fast.GrowOgg)
                        src = decode_fast.GrowOgg(self, f"/proc/{os.getpid()}/fd/{f.fileno()}",
                                                  threads=self.h.dec_threads, workers=self.h.opus_workers)
                else:
                    src = decode_fast.open_source(f, threads=self.h.dec_threads, proc=self.h.dec_proc,
                                                  opus_workers=self.h.opus_workers)
            except decode_fast.NotStreamable:
                return self.spec_fail("format")
            except _Stop:
                return
            except Exception as e:  # noqa
                return self.fail(415, f"could not decode the audio file: {str(e)[:160]}")
            self.src = src                               # (go(): the first region is known; abort(): cancel)
            if self.cancelled:                           # (a cancel that came before src was set)
                src.abort()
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
                    a, k = limit(a)                      # full scale, before the gain, the VAD and the card see it
                    self.clipped += k
                    n0 = self.n_dec
                    if n0 + len(a) > lim:
                        raise OverflowError
                    if n0 + len(a) > self.cap:
                        self._grow(n0 + len(a))
                    pwrite_all(self.pcm_fd, a.tobytes(), n0 * 4)     # complete (or an error) before n_dec moves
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
                    if self.grow:                        # the complete upload must decode exactly like this
                        self.wait(1 << 62)
                        why = src.verify(f, self.max_s)
                        if why is not None:
                            return self.spec_fail(why)
                        with self.cv:
                            if self.cancelled or self.failed:
                                return
                            self.verified = True
                        emit(dict(ev="verified", id=self.id, t=time.monotonic()))
                    self.stats["decode_frames"] = meta.get("frames")
                except _Stop:
                    return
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
            emit(dict(ev="short", id=self.id, n=n, decode_s=dt, clipped=self.clipped))
            return
        emit(dict(ev="decoded", id=self.id, n=n, decode_s=dt, t=time.monotonic(), clipped=self.clipped))

    def _start_vad(self):
        # vad_filter=false wins over vad_sequential (a diagnostic of the VAD): no VAD, one region, as the server labels it
        target = self._novad if not self.vad else self._vad_seq if self.sequential else self._vad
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
            first = coll["first"] is None
            if first:
                coll["first"] = t
            coll["last"] = t
            ev = dict(ev="region", id=self.id, lo=int(lo), hi=int(hi), t=t)
            if speech is not None:
                ev["speech"] = speech
            emit(ev)
            go = getattr(getattr(self, "src", None), "go", None)
            if first and go is not None:
                go()                                      # an Ogg Opus decode may now start its workers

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
        self.opus_workers = a.opus_workers if self.dec_proc else 0
        if self.dec_proc:
            decode_fast.TAG = a.tag
            decode_fast.OPUS_W = self.opus_workers
            decode_fast.prestart()
        self.model = vad_exact.SplitSilero(a.vad_model_dir)
        import hashlib
        src_sha = hashlib.sha256(open(MODEL_PATH, "rb").read()).hexdigest()
        if self.model.info.get("source_sha256") != src_sha:     # split from another model file: refuse to start
            raise SystemExit(f"prep_helper: the split Silero model in {a.vad_model_dir or vad_exact.DEFAULT_DIR} was not "
                             f"made from {MODEL_PATH}; run split_model.py again")
        self.pool = ThreadPoolExecutor(max_workers=a.vad_threads, thread_name_prefix="vad")
        # utterance VAD: its own pool (front-end sessions are per thread: created here, not on the first request) and
        # a stack of recurrent-part sessions (state is per call: vad_exact.Recurrent)
        self.utt_threads = max(1, a.utt_vad_threads)
        self.utt_pool = ThreadPoolExecutor(max_workers=self.utt_threads, thread_name_prefix="uvad")
        bar = threading.Barrier(self.utt_threads)
        warm = np.zeros((1, WINDOW + CONTEXT), np.float32)
        for f in [self.utt_pool.submit(lambda: (bar.wait(30), self.model.front(warm))) for _ in range(self.utt_threads)]:
            f.result()
        # requests run in persistent threads: a fresh thread per request made the whole-array _agc of 30 s take
        # 11 - 15 ms instead of 5.3 ms (2026-12-15; inferred: allocator pages of short-lived
        # threads are faulted in again on every call)
        self.utt_req = ThreadPoolExecutor(max_workers=2, thread_name_prefix="uvad-req")
        self.rnn_lock = threading.Lock()
        self.rnn_free = [self.model.recurrent().s for _ in range(2)]
        self.jobs = {}
        OVR.seq = type("Seq", (), {})()
        OVR.seq.session = session(4)

    def serve(self):
        emit(dict(ev="ready", pid=os.getpid(), av=av.__version__, onnxruntime=onnxruntime.__version__,
                  numpy=np.__version__, piece=self.piece, warmup=0, threads=self.pool._max_workers, utt_vad_threads=self.utt_threads, vad="split", decode_proc=self.dec_proc,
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
            elif op == "vad":
                _, fds, _, _ = socket.recv_fds(SOCK, 64, 1)
                self.utt_req.submit(utt_vad, self, msg, fds[0])
            elif op in ("data", "end"):
                j = self.jobs.get(msg.get("id"))
                if j is not None:
                    j.feed(int(msg["nbytes"]), op == "end")
            elif op == "cancel":
                j = self.jobs.get(msg.get("id"))
                if j is not None:
                    with j.cv:
                        j.cancelled = True
                        j.cv.notify_all()
                    j.abort()                            # (a job thread blocked in a read of its decoder process)

    def rnn_get(self):
        with self.rnn_lock:
            sess = self.rnn_free.pop() if self.rnn_free else None
        return vad_exact.Recurrent(sess if sess is not None else self.model.recurrent().s)

    def rnn_put(self, rec):
        with self.rnn_lock:
            self.rnn_free.append(rec.s)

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
    ap.add_argument("--utt-vad-threads", type=int, default=6, help="front-end threads of the utterance VAD (\"vad\" op)")
    ap.add_argument("--warmup", type=int, default=0, help="ignored (the parallel VAD is exact; kept for old callers)")
    ap.add_argument("--vad-model-dir", default=None, help="split Silero model (default <sys.prefix>/share/silero_split)")
    ap.add_argument("--decode-threads", type=int, default=4, help="FLAC frame threads")
    ap.add_argument("--decode-proc", choices=("on", "off"), default="on",
                    help="decode streams that need the resampler (other rates, stereo) in a decoder process")
    ap.add_argument("--opus-workers", type=int, default=OPUS_WORKERS,
                    help="worker processes per mono Ogg Opus job (decode_fast.OpusPar; 0: decoded in one piece)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    SOCK = socket.socket(fileno=a.sock_fd)
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    Helper(a).serve()
    os._exit(0)


if __name__ == "__main__":
    main()
