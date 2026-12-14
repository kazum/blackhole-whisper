"""Fast decoding to float32 mono 16 kHz with the samples of the helper's PyAV path (prep_helper.py Job._decode:
PyAV decode + AudioResampler(format="flt", layout="mono", rate=16000)), bit for bit.

  src = open_source(fileobj, threads=4)    # fileobj: seekable binary file (the helper's dup of the upload memfd)
  src.meta -> dict(in_rate, in_channels, codec, est_s, path=<which fast path>)
  for a in src.chunks(): ...               # float32 1-D arrays in time order (first chunk small: early first samples)
  src.close()

Paths (decided from FFmpeg's own view of the file: codec, rate, layout, first packet position, stream duration):
  "pcm16k"   PCM WAV (s16 / s24 / s32 / f32 little endian) at 16 kHz, mono (or s16 stereo): no decoder, no resampler;
             numpy reads the data chunk from an mmap and converts sample by sample exactly as swresample does
             (s16: x * 2^-15; s24 / s32: float(x) * 2^-31; f32: copy; s16 stereo: L * c + R * c in float32,
             c = float(M_SQRT1_2): swresample's stereo -> mono matrix, not normalised; values may exceed 1).
  "pcm"      PCM WAV at another rate or layout: numpy -> large AudioFrames -> the same AudioResampler (its output does
             not depend on how the input is cut into frames: checked bit for bit on the test audio)
  "pyav"     everything else: PyAV decode (in its own thread unless 16 kHz mono; FLAC with frame threads), frames gathered in an AudioFifo
             (pts dropped) and resampled in large frames; decoded frames that are already 16 kHz mono (flt / s16 / s32,
             packed or planar) skip the resampler (sample-wise conversion as swresample's).
  "pyav-proc"  the "pyav" path for streams that need the resampler (other rates, stereo), run by the same code in a
             decoder process (python decode_fast.py --serve: one job per process, a warm one is kept ready by
             prestart()); the samples come back through a pipe. In the caller's process the decoder and resampler
             compete for the GIL with the caller's other threads (the VAD); in their own process they do not.
Anything unexpected falls back to "pyav" (same samples, just not faster); decode_fast never changes what is decoded.
"""
import json, mmap, os, queue, struct, subprocess, sys, threading

import numpy as np
import av

SR = 16000
FIRST = SR                       # first chunk: 1 s (time to first samples)
CHUNK = 30 * SR                  # later chunks (output samples)
PCM_CODECS = {"pcm_s16le": (np.int16, 2), "pcm_s24le": (None, 3), "pcm_s32le": (np.int32, 4), "pcm_f32le": (np.float32, 4)}


def _channels(cc):
    try:
        return cc.channels
    except AttributeError:
        return cc.layout.nb_channels


def _riff_data(mm):
    """(data_off, declared size or None) of a RIFF/WAVE file's data chunk, walking chunks as FFmpeg does; None if odd."""
    if len(mm) < 12 or mm[0:4] != b"RIFF" or mm[8:12] != b"WAVE":
        return None
    p = 12
    while p + 8 <= len(mm):
        tag, size = mm[p:p + 4], int.from_bytes(mm[p + 4:p + 8], "little")
        if tag == b"data":
            return p + 8, (None if size in (0, 0xFFFFFFFF) else size)
        if size & 1:                                    # padding byte rules: leave it to FFmpeg
            return None
        p += 8 + size
    return None


def probe_wav_path(path):
    with open(path, "rb") as f:
        return probe_wav(f)


def probe_wav(f):
    """FFmpeg's view of a PCM WAV + where its samples are: dict or None (not a plain PCM WAV)."""
    f.seek(0)
    try:
        with av.open(f, mode="r") as c:
            if c.format.name != "wav" or not c.streams.audio:
                return None
            st = c.streams.audio[0]
            cc = st.codec_context
            if cc.name not in PCM_CODECS:
                return None
            pkt = next(c.demux(st))
            info = dict(codec=cc.name, rate=cc.sample_rate, channels=_channels(cc), data_off=pkt.pos,
                        duration=st.duration, block_align=PCM_CODECS[cc.name][1] * _channels(cc),
                        est_s=c.duration / 1e6 if c.duration else None, layout=cc.layout.name)
    except (av.error.FFmpegError, StopIteration, ValueError):
        return None
    finally:
        f.seek(0)
    size = os.fstat(f.fileno()).st_size
    mm = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ) if size else None
    try:
        rd = _riff_data(mm) if mm is not None else None
    finally:
        if mm is not None:
            mm.close()
    if rd is None or rd[0] != info["data_off"]:
        return None
    end = size if rd[1] is None else min(size, rd[0] + rd[1])
    if (end - rd[0]) % info["block_align"]:            # partial last sample: FFmpeg's decoder rejects it (415)
        return None
    n = (end - rd[0]) // info["block_align"]
    if info["duration"] is not None and info["duration"] != n:     # FFmpeg's sample count must agree
        return None
    info["data_end"], info["n"] = end, n
    return info


def pcm_to_float(raw, codec, ch):
    """interleaved PCM bytes (whole blocks) -> float32 mono, as swresample converts (no rate change)."""
    if codec == "pcm_s24le":
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)) << 8
        x = v.astype(np.float32) * np.float32(2.0 ** -31)
    else:
        dt = PCM_CODECS[codec][0]
        v = np.frombuffer(raw, dt)
        if codec == "pcm_s16le":
            x = v.astype(np.float32) * np.float32(2.0 ** -15)
        elif codec == "pcm_s32le":
            x = v.astype(np.float32) * np.float32(2.0 ** -31)
        else:
            x = v.copy()
    if ch == 1:
        return x
    x = x.reshape(-1, ch)
    c = np.float32(np.sqrt(0.5))         # swresample's stereo -> mono matrix: M_SQRT1_2 each, not normalised, no FMA
    return x[:, 0] * c + x[:, 1] * c


# which (codec, channels) at 16 kHz take the sample-wise path; the rest go through the resampler (exactness checked
# on test files for each entry)
# FFmpeg's names for a WAV's layout: plain WAVE_FORMAT_PCM has no channel mask ("1 channels" / "2 channels", which
# swresample treats as the default mono / stereo layout); any other mask goes to the PyAV path
LAYOUTS = {1: ("mono", "1 channels"), 2: ("stereo", "2 channels")}
SAMPLEWISE = {("pcm_s16le", 1), ("pcm_s16le", 2), ("pcm_s24le", 1), ("pcm_s32le", 1), ("pcm_f32le", 1)}


class Source:
    def __init__(self, f, threads=4, proc=False):
        self.f, self.threads = f, threads
        self.mm, self.child = None, None
        info = probe_wav(f)
        self.info = info
        lay_ok = info is not None and info["layout"] in LAYOUTS.get(info["channels"], ())
        if lay_ok and info["rate"] == SR and (info["codec"], info["channels"]) in SAMPLEWISE:
            self.path = "pcm16k"
        elif lay_ok and info["codec"] in ("pcm_s16le", "pcm_f32le", "pcm_s32le"):
            self.path = "pcm"
        else:
            self.path = "pyav"
        if self.path == "pyav":
            self.c = av.open(f, mode="r")
            if not self.c.streams.audio:
                self.c.close()
                raise ValueError("no audio stream")
            st = self.c.streams.audio[0]
            cc = st.codec_context
            est = self.c.duration / 1e6 if self.c.duration else (float(st.duration * st.time_base) if st.duration else None)
            self.meta = dict(in_rate=cc.sample_rate, in_channels=_channels(cc), codec=cc.name, est_s=est, path="pyav")
            if proc and not (cc.sample_rate == SR and _channels(cc) == 1):
                self.path = self.meta["path"] = "pyav-proc"
        else:
            self.mm = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
            self.meta = dict(in_rate=info["rate"], in_channels=info["channels"], codec=info["codec"],
                             est_s=info["est_s"], path=self.path)

    def close(self):
        if self.mm is not None:
            self.mm.close()
            self.mm = None
        if self.child is not None:                       # cancelled or failed early: the process is not needed
            _end(self.child)
            self.child = None
        if self.path in ("pyav", "pyav-proc"):
            th = getattr(self, "_th", None)
            if th is not None:                           # the decoding thread uses the container: end it first
                self._stop.set()
                th.join()
            self.c.close()

    def chunks(self):
        return getattr(self, "_" + self.path.replace("-", "_"))()

    # ---- "pyav" in a decoder process ----------------------------------------------------------------------------------
    def _pyav_proc(self):
        self.child = ch = _take()
        msg = dict(path=f"/proc/{os.getpid()}/fd/{self.f.fileno()}", threads=self.threads)
        ch.stdin.write((json.dumps(msg) + "\n").encode())
        ch.stdin.flush()
        fd = ch.stdout.fileno()

        def fill(buf):                                   # exactly len(buf) bytes from the pipe
            mv, got = memoryview(buf).cast("B"), 0
            while got < len(mv):
                k = os.readv(fd, [mv[got:]])
                if k == 0:
                    raise RuntimeError("the decoder process ended without a result")
                got += k
            return buf

        while True:
            h = bytes(fill(bytearray(9)))
            kind, n = h[:1], struct.unpack("<Q", h[1:])[0]
            if kind == b"D":
                yield fill(np.empty(n // 4, np.float32))
                continue
            body = bytes(fill(bytearray(n)))
            if kind == b"M":
                self.meta.update(json.loads(body))
            elif kind == b"E":
                e = json.loads(body)
                msg = e["msg"].replace(e["name"], str(self.c.name)) if e["name"] else e["msg"]
                raise (ValueError if e["cls"] in ("ValueError", "FFmpegError") else RuntimeError)(msg)
            elif kind == b"Z":
                break
        ch.stdin.close()
        ch.wait()
        self.child = None

    # ---- PCM WAV, 16 kHz: sample-wise ------------------------------------------------------------------------------
    def _pcm16k(self):
        i = self.info
        ba, p, end, first = i["block_align"], i["data_off"], i["data_off"] + i["n"] * i["block_align"], True
        while p < end:
            q = min(end, p + (FIRST if first else CHUNK) * ba)
            first = False
            yield pcm_to_float(self.mm[p:q], i["codec"], i["channels"])
            p = q

    # ---- PCM WAV, other rates: numpy frames -> the AudioResampler ---------------------------------------------------
    def _pcm(self):
        i = self.info
        ba, p, end = i["block_align"], i["data_off"], i["data_off"] + i["n"] * i["block_align"]
        fmt = {"pcm_s16le": ("s16", np.int16), "pcm_s32le": ("s32", np.int32), "pcm_f32le": ("flt", np.float32)}[i["codec"]]
        lay = "mono" if i["channels"] == 1 else "stereo"
        rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
        step = i["rate"]                                 # input samples per frame (1 s)
        while True:
            fr = None
            if p < end:
                q = min(end, p + step * ba)
                v = np.frombuffer(self.mm[p:q], fmt[1]).reshape(1, -1)
                fr = av.AudioFrame.from_ndarray(v, format=fmt[0], layout=lay)
                fr.sample_rate = i["rate"]
                p = q
            outs = [o.to_ndarray().reshape(-1) for o in rs.resample(fr)]
            if outs:
                yield outs[0] if len(outs) == 1 else np.concatenate(outs)
            if fr is None:
                break

    # ---- everything else: PyAV ---------------------------------------------------------------------------------------
    def _frames(self):
        """decoded frames; for streams that need the resampler from a decoding thread (decoder and resampler overlap:
        FFmpeg releases the GIL inside); an exception in the decoder is raised here, in the consumer."""
        c = self.c
        st = c.streams.audio[0]
        if st.codec_context.name == "flac" and self.threads > 1:   # FLAC frames decode independently (exact)
            st.codec_context.thread_type = "FRAME"
            st.codec_context.thread_count = self.threads
        cc = st.codec_context
        if cc.sample_rate == SR and _channels(cc) == 1:   # sample-wise case: little to overlap, a thread only costs
            yield from c.decode(st)
            return
        q, stop = queue.Queue(16), threading.Event()
        self._stop = stop

        def put(x):
            while not stop.is_set():
                try:
                    q.put(x, timeout=0.5)
                    return True
                except queue.Full:
                    pass
            return False

        def run():
            try:
                batch = []
                for fr in c.decode(st):
                    batch.append(fr)
                    if len(batch) >= 16:
                        if not put(batch):
                            return
                        batch = []
                put(batch)
                put(None)
            except BaseException as e:  # noqa
                put(e)
        self._th = threading.Thread(target=run, daemon=True, name="decode")
        self._th.start()
        while True:
            b = q.get()
            if b is None:
                return
            if isinstance(b, BaseException):
                raise b
            yield from b

    def _pyav(self):
        rs = None
        fifo = av.AudioFifo()
        frames = self._frames()
        out, nout, first = [], 0, True
        samplewise, setup = None, None
        while True:
            fr = next(frames, None)
            if fr is not None and samplewise is None:
                setup = (fr.format.name, fr.layout.name, fr.sample_rate)
                samplewise = (fr.sample_rate == SR and fr.layout.name in LAYOUTS[1] and fr.format.name in FRAME_CONV
                              and not os.environ.get("DF_NO_SAMPLEWISE"))
                conv = FRAME_CONV.get(fr.format.name)
                self.meta["frames"] = f"{fr.format.name}/{fr.layout.name}/{fr.sample_rate}: " + \
                    ("sample-wise" if samplewise else "resampler")
                if not samplewise:
                    rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
            if samplewise:
                if fr is not None:
                    if (fr.format.name, fr.layout.name, fr.sample_rate) != setup:   # as the AudioResampler would
                        raise ValueError("Frame does not match AudioResampler setup.")
                    out.append(conv(fr))
                    nout += fr.samples
            else:
                if fr is not None:
                    fr.pts = None
                    fifo.write(fr)
                big = fifo.read(fifo.samples) if (fr is None or fifo.samples >= self.meta["in_rate"]) and fifo.samples else None
                if big is not None or fr is None:
                    if big is not None:
                        big.pts = None
                    for o in rs.resample(big):
                        out.append(o.to_ndarray().reshape(-1))
                        nout += len(out[-1])
                    if fr is None:
                        for o in rs.resample(None):
                            out.append(o.to_ndarray().reshape(-1))
                            nout += len(out[-1])
            if out and (fr is None or nout >= (FIRST if first else CHUNK // 6)):
                first = False
                yield out[0].copy() if len(out) == 1 else np.concatenate(out)
                out, nout = [], 0
            if fr is None:
                break


def _f(fr):
    return np.frombuffer(fr.planes[0], np.float32, count=fr.samples)


def _s16(fr):
    return np.frombuffer(fr.planes[0], np.int16, count=fr.samples).astype(np.float32) * np.float32(2.0 ** -15)


def _s32(fr):
    return np.frombuffer(fr.planes[0], np.int32, count=fr.samples).astype(np.float32) * np.float32(2.0 ** -31)


# decoded mono 16 kHz frames: sample-wise conversion as swresample does it (exactness checked per format on test files)
FRAME_CONV = {"flt": _f, "fltp": _f, "s16": _s16, "s16p": _s16, "s32": _s32, "s32p": _s32}


def open_source(f, threads=4, proc=False):
    """proc=True: streams that need the resampler are decoded in a decoder process (path "pyav-proc")."""
    return Source(f, threads, proc)


# ---- decoder processes ---------------------------------------------------------------------------------------------
_warm, _warm_lock = [], threading.Lock()
TAG = ""                        # put on the decoder processes' command line (the caller's tag: found by pkill -f)


def _spawn():
    p = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "--serve"] + ([TAG] if TAG else []), stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=None, bufsize=0, close_fds=True)
    try:
        import fcntl
        fcntl.fcntl(p.stdout.fileno(), 1031, 1 << 20)          # F_SETPIPE_SZ: 1 MB pipe (fewer wake-ups)
    except OSError:
        pass
    return p


def _end(p):
    try:
        p.kill()
    except OSError:
        pass
    p.wait()


def prestart():
    """keep one decoder process ready (imports done), so that a job does not wait for its start."""
    with _warm_lock:
        _warm[:] = [p for p in _warm if p.poll() is None]
        if not _warm:
            _warm.append(_spawn())


def _take():
    with _warm_lock:
        p = None
        while _warm and p is None:
            q = _warm.pop()
            p = q if q.poll() is None else None
    if p is None:
        p = _spawn()
    threading.Thread(target=prestart, daemon=True, name="decode-prestart").start()
    return p


def _serve():
    """decoder process: one job per process. stdin: one JSON line {path, threads}; stdout: records kind (1 byte) +
    length (u64 LE) + body: M meta JSON, D float32 samples, E error JSON, Z end."""
    out = sys.stdout.buffer
    line = sys.stdin.buffer.readline()
    if not line:
        return
    m = json.loads(line)

    def put(kind, body):
        out.write(kind + struct.pack("<Q", len(body)))
        out.write(body)

    name = None
    try:
        with open(m["path"], "rb") as f:
            src = Source(f, m["threads"])
            name = str(src.c.name) if src.path == "pyav" else None
            try:
                for a in src.chunks():
                    put(b"D", memoryview(np.ascontiguousarray(a, np.float32)).cast("B"))
                put(b"M", json.dumps({"frames": src.meta.get("frames")}).encode())
            finally:
                src.close()
        put(b"Z", b"")
    except BrokenPipeError:
        return
    except BaseException as e:  # noqa
        cls = "FFmpegError" if isinstance(e, av.error.FFmpegError) else type(e).__name__
        try:
            put(b"E", json.dumps(dict(cls=cls, msg=str(e), name=name)).encode())
        except BrokenPipeError:
            pass
    out.flush()


if __name__ == "__main__" and sys.argv[1:2] == ["--serve"]:
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # the caller ends it (pipe closed or killed; SIGTERM: default)
    _serve()
