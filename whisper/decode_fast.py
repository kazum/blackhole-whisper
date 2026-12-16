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
  "opus-par"   mono Ogg Opus (open_source(..., opus_workers=N > 0)): the decoder process cuts the packet stream into
             pieces where FFmpeg's Opus decoder state is reset and has worker processes (decode_fast.py --opus-worker)
             decode and resample them; checked at every boundary, any doubt -> the "pyav" code from the start (OpusPar).
GrowOgg: Ogg Opus from an upload that is still arriving (prep_helper grow jobs), read by FFmpeg as a stream.
Anything unexpected falls back to "pyav" (same samples, just not faster); decode_fast never changes what is decoded.
"""
import json, mmap, os, queue, struct, subprocess, sys, threading, time, zlib

OPUS_NICE = 10                  # Opus worker processes run at this niceness (set before their imports): they yield to the
                                # server, the helper's VAD and the coordinating decoder process, and their start-up (a
                                # replacement set is started with every job) does not slow down a running job
if __name__ == "__main__" and sys.argv[1:2] in (["--opus-worker"], ["--opus-planner"]):
    os.nice(OPUS_NICE)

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


def _wlock(ch):
    """the lock for lines to a decoder process's stdin (the upload's growth and the go line come from two threads)"""
    lk = getattr(ch, "_wlock", None)
    if lk is None:
        lk = ch.__dict__.setdefault("_wlock", threading.Lock())
    return lk


def _go(ch):
    if ch is None:
        return
    try:
        with _wlock(ch):
            ch.stdin.write(b'{"go": true}\n')
            ch.stdin.flush()
    except (OSError, ValueError, AttributeError):
        pass                                             # the process has ended or its input is closed


class Source:
    def __init__(self, f, threads=4, proc=False, opus_workers=0):
        self.f, self.threads = f, threads
        self.mm, self.child = None, None
        self.opus_workers = 0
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
                if opus_workers > 0 and is_opus_par(self.c):
                    self.opus_workers = opus_workers
                    self.path = self.meta["path"] = "opus-par"
        else:
            self.mm = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
            self.meta = dict(in_rate=info["rate"], in_channels=info["channels"], codec=info["codec"],
                             est_s=info["est_s"], path=self.path)

    @classmethod
    def on_container(cls, c, threads=4):
        """the plain "pyav" path on an open container (the parallel Opus path's fallback)"""
        self = cls.__new__(cls)
        self.f, self.threads, self.mm, self.child, self.c, self.path = None, threads, None, None, c, "pyav"
        st = c.streams.audio[0]
        cc = st.codec_context
        self.meta = dict(in_rate=cc.sample_rate, in_channels=_channels(cc), codec=cc.name, est_s=None, path="pyav")
        return self

    def close(self):
        if self.mm is not None:
            self.mm.close()
            self.mm = None
        if self.child is not None:                       # cancelled or failed early: the process is not needed
            _end(self.child, term=self.path == "opus-par")
            self.child = None
        if self.path in ("pyav", "pyav-proc", "opus-par"):
            th = getattr(self, "_th", None)
            if th is not None:                           # the decoding thread uses the container: end it first
                self._stop.set()
                th.join()
            self.c.close()

    def chunks(self):
        return getattr(self, "_" + self.path.replace("-", "_"))()

    # ---- "pyav" in a decoder process ----------------------------------------------------------------------------------
    opus_hold_s = None                                   # (tests) OPUS_HOLD_S for this job's decoder process
    opus_stall_s = None                                  # (tests) OPUS_STALL_S for this job's decoder process
    aborted = False

    def abort(self):
        """(another thread: the job was cancelled) end the decoder process now, so that a read of its pipe in the job's
        thread ends (with an error); the job thread's close() reaps it. No effect on paths without a decoder process."""
        self.aborted = True
        ch = self.child
        if ch is not None:
            _abort(ch)

    def _opus_par(self):
        extra = dict(mode="opus", workers=self.opus_workers)
        if self.opus_hold_s is not None:
            extra["hold_s"] = self.opus_hold_s
        if self.opus_stall_s is not None:
            extra["stall_s"] = self.opus_stall_s
        yield from self._pyav_proc(extra, defer_s=OPUS_REPL_S)
        threading.Thread(target=prestart, daemon=True, name="decode-prestart").start()

    def _pyav_proc(self, extra=None, defer_s=None):
        self.child = ch = _take(defer_s)
        if self.aborted:                                 # (abort() came before the process was taken)
            _abort(ch)
        msg = dict(path=f"/proc/{os.getpid()}/fd/{self.f.fileno()}", threads=self.threads, **(extra or {}))
        ch.stdin.write((json.dumps(msg) + "\n").encode())
        ch.stdin.flush()
        return self._records(ch)

    def go(self):
        """the first VAD region is known: the Ogg Opus workers may start (no effect on other paths)"""
        _go(self.child if self.path in ("opus-par", "opus-grow") else None)

    def _records(self, ch):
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
                c = getattr(self, "c", None)
                msg = e["msg"].replace(e["name"], str(c.name)) if e["name"] and c is not None else e["msg"]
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


# ---- PCM WAV from an upload that is still arriving ------------------------------------------------------------------
# FFmpeg asks for the file size (a seek relative to the end) when it opens any format, so the paths above need the
# complete file. For PCM WAV the header is read here provisionally, the samples are converted as the bytes arrive,
# exactly as Source does it for the complete file, and verify() compares the provisional view with probe_wav() on the
# complete file at the end: any difference -> the caller decodes the complete file again (Source).
class NotStreamable(Exception):
    pass


KS_TAIL = bytes.fromhex("000000001000800000aa00389b71")    # KSDATAFORMAT_SUBTYPE_PCM / _IEEE_FLOAT after the tag
WAV_HEAD_MAX = 1 << 20                                      # the data chunk must start within this


def wav_head(read_at):
    """provisional view of a RIFF/WAVE file from its first bytes (read_at(off, n) -> bytes, shorter only at the end):
    dict(codec, rate, channels, block_align, data_off, size: declared data size or None) or None."""
    h = read_at(0, 12)
    if len(h) < 12 or h[:4] != b"RIFF" or h[8:12] != b"WAVE":
        return None
    p, fmt = 12, None
    while True:
        if p + 8 > WAV_HEAD_MAX:
            return None
        c = read_at(p, 8)
        if len(c) < 8:
            return None
        tag, size = c[:4], int.from_bytes(c[4:8], "little")
        if tag == b"data":
            break
        if tag == b"fmt ":
            if not 16 <= size <= 64 or fmt is not None:
                return None
            fmt = read_at(p + 8, size)
            if len(fmt) < size:
                return None
        if size & 1:                                        # as _riff_data: padding rules are left to FFmpeg
            return None
        p += 8 + size
    if fmt is None:
        return None
    wtag, ch, rate, _, ba, bits = struct.unpack("<HHIIHH", fmt[:16])
    if wtag == 0xFFFE:
        if len(fmt) < 40 or fmt[26:40] != KS_TAIL:
            return None
        valid, mask = struct.unpack("<HI", fmt[18:24])
        if valid != bits or mask != {1: 0x4, 2: 0x3}.get(ch):
            return None
        wtag = int.from_bytes(fmt[24:26], "little")
    codec = {(1, 16): "pcm_s16le", (1, 24): "pcm_s24le", (1, 32): "pcm_s32le", (3, 32): "pcm_f32le"}.get((wtag, bits))
    if codec is None or ch not in (1, 2) or ba != ch * bits // 8 or rate < 1000:
        return None
    return dict(codec=codec, rate=rate, channels=ch, block_align=ba, data_off=p + 8,
                size=None if size in (0, 0xFFFFFFFF) else size)


def wav_path(codec, rate, channels):
    """Source's choice for a plain PCM WAV with a mono / stereo layout"""
    if rate == SR and (codec, channels) in SAMPLEWISE:
        return "pcm16k"
    if codec in ("pcm_s16le", "pcm_f32le", "pcm_s32le"):
        return "pcm"
    return "pyav"


class GrowSource:
    """PCM WAV ("pcm16k" / "pcm" path) from a growing input. gin: wait(off) -> valid bytes (blocks until off are valid
    or the input is complete; then the final size), read_at(off, n) -> bytes (blocks likewise; shorter only at the end).
    Raises NotStreamable when the first bytes are not such a WAV."""

    def __init__(self, gin):
        self.gin = gin
        h = wav_head(gin.read_at)
        if h is None:
            raise NotStreamable("not a plain PCM WAV")
        path = wav_path(h["codec"], h["rate"], h["channels"])
        if path == "pyav" or (h["size"] is not None and h["size"] % h["block_align"]):
            raise NotStreamable("not a fast-path WAV")
        self.h, self.path = h, path
        self.n = None if h["size"] is None else h["size"] // h["block_align"]
        self.end_off = None                              # where conversion stopped (input offset)
        self.meta = dict(in_rate=h["rate"], in_channels=h["channels"], codec=h["codec"],
                         est_s=None if self.n is None else self.n / h["rate"], path=path)

    def close(self):
        pass

    def abort(self):
        pass                                             # (no process: a cancelled job's input wait ends by itself)

    def chunks(self):
        return self._pcm16k() if self.path == "pcm16k" else self._pcm()

    def _take(self, p, lim, need):
        """input [p, q) in whole blocks, q <= lim; waits until `need` bytes past p are valid (or the end)"""
        ba = self.h["block_align"]
        avail = self.gin.wait(min(lim, p + need))
        q = p + (min(lim, avail) - p) // ba * ba
        return q

    def _pcm16k(self):
        h = self.h
        ba, p = h["block_align"], h["data_off"]
        end = None if self.n is None else p + self.n * ba
        first = True
        while end is None or p < end:
            want = (FIRST if first else CHUNK) * ba
            lim = p + want if end is None else min(end, p + want)
            q = self._take(p, lim, SR * ba)              # at least 1 s (or the rest) per chunk
            if q <= p:
                break                                    # the input ended early (verify() reports it)
            yield pcm_to_float(self.gin.read_at(p, q - p), h["codec"], h["channels"])
            p, first = q, False
        self.end_off = p

    def _pcm(self):
        h = self.h
        ba, p = h["block_align"], h["data_off"]
        end = None if self.n is None else p + self.n * ba
        fmt = {"pcm_s16le": ("s16", np.int16), "pcm_s32le": ("s32", np.int32), "pcm_f32le": ("flt", np.float32)}[h["codec"]]
        lay = "mono" if h["channels"] == 1 else "stereo"
        rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
        step = h["rate"]                                  # input samples per frame (1 s), as Source._pcm
        while True:
            fr = None
            if end is None or p < end:
                lim = p + step * ba if end is None else min(end, p + step * ba)
                q = self._take(p, lim, lim - p)          # a whole frame (or the rest)
                if q > p:
                    v = np.frombuffer(self.gin.read_at(p, q - p), fmt[1]).reshape(1, -1)
                    fr = av.AudioFrame.from_ndarray(v, format=fmt[0], layout=lay)
                    fr.sample_rate = h["rate"]
                    p = q
            outs = [o.to_ndarray().reshape(-1) for o in rs.resample(fr)]
            if outs:
                yield outs[0] if len(outs) == 1 else np.concatenate(outs)
            if fr is None:
                break
        self.end_off = p

    def verify(self, f, max_s):
        """after the input is complete: None if Source on the complete file (f) decodes exactly the bytes converted
        here the same way and today's duration check passes; else the reason"""
        info = probe_wav(f)
        if info is None:
            return "probe"
        h = self.h
        if not info["layout"] in LAYOUTS.get(info["channels"], ()):
            return "layout"
        if (info["codec"], info["rate"], info["channels"], info["block_align"], info["data_off"]) != \
                (h["codec"], h["rate"], h["channels"], h["block_align"], h["data_off"]):
            return "header"
        if wav_path(info["codec"], info["rate"], info["channels"]) != self.path:
            return "path"
        if self.end_off is None or info["n"] != (self.end_off - h["data_off"]) // h["block_align"] or \
                info["data_end"] != self.end_off:
            return "length"
        est = info["est_s"]
        if est is not None and est > max_s * 1.01 + 1:
            return "limit"
        return None


# ---- Ogg Opus: page structure, streaming, parallel decoding ---------------------------------------------------------
# Streaming (an upload that is still arriving). FFmpeg's Ogg demuxer differs between a seekable and a non-seekable
# input only in (libavformat/oggdec.c, FFmpeg 9.0.2): ogg_get_length() (seekable only: reads the last 64 kB for the
# duration, then re-reads the first packets for the start time; the stream state is saved and restored around both,
# and the Opus parser's own state (cur_dts) is reset at the first data packet either way), and ogg_read_page()'s resync
# (seekable only: after a page that does not start where the previous one ended it seeks back and searches again).
# Pre-skip (start trimming) comes from the OpusHead packet and end trimming from the EOS page's granule position in
# both cases (oggparseopus.c). So for a file that is exactly a sequence of valid pages (OggScan below) the packets and
# their side data, hence the decoded samples, are the same whether FFmpeg reads it seekable or not; only the
# duration estimate differs (taken from a seekable open of the complete file at the end, as before).
OGG_REV = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], np.uint8)


def ogg_crc(page):
    """the Ogg page checksum (CRC-32, polynomial 0x04C11DB7, not reflected, init 0) of a page whose CRC field is zeroed:
    zlib's reflected CRC-32 over bit-reversed bytes, reflected back"""
    import zlib
    r = zlib.crc32(OGG_REV[np.frombuffer(page, np.uint8)].tobytes(), 0xFFFFFFFF) ^ 0xFFFFFFFF
    return int(f"{r:032b}"[::-1], 2)


def opus_head(pkt):
    """OpusHead packet -> dict(channels, pre_skip, family) or None"""
    if len(pkt) < 19 or pkt[:8] != b"OpusHead" or pkt[8] & 0xF0:
        return None
    return dict(channels=pkt[9], pre_skip=int.from_bytes(pkt[10:12], "little"), family=pkt[18])


class OggScan:
    """The page structure of an Ogg file, fed as it arrives (feed(data_so_far) with the bytes from offset 0; only the
    new part is parsed). ok(size) at the end: the file is exactly a sequence of pages from offset 0 to its end, each
    with capture pattern, version 0 and a valid CRC, all of one logical stream (one serial number, BOS on the first page
    only, EOS on the last page only if at all), whose first page holds exactly the OpusHead packet. `err` is set as
    soon as a violation shows (the bytes after a bad page are not parsed)."""

    def __init__(self):
        self.off, self.pages, self.serial, self.err, self.eos = 0, 0, None, None, False
        self.head = None                                 # opus_head() of the first packet
        self.granule = -1                                # granule position of the last complete page (-1: none)
        self.hdr_end = None                              # end of the page that completes the second packet (OpusTags)
        self.packets_done = 0                            # complete packets so far (for hdr_end)
        self.open_end = None                             # end of the first page after hdr_end (a file FFmpeg can open)

    def feed(self, mv, crc=True):
        """mv: the file's bytes [0, n) (memoryview / bytes); parses the complete pages in it past self.off"""
        n = len(mv)
        while self.err is None:
            p = self.off
            if p + 27 > n:
                return
            h = bytes(mv[p:p + 27])
            if h[:4] != b"OggS" or h[4] != 0:
                self.err = "page"
                return
            ns = h[26]
            if p + 27 + ns > n:
                return
            seg = bytes(mv[p + 27:p + 27 + ns])
            size = 27 + ns + sum(seg)
            if p + size > n:
                return
            flags, gp, serial = h[5], int.from_bytes(h[6:14], "little", signed=True), int.from_bytes(h[14:18], "little")
            if crc:
                page = bytearray(mv[p:p + size])
                want = int.from_bytes(page[22:26], "little")
                page[22:26] = b"\0\0\0\0"
                if ogg_crc(page) != want:
                    self.err = "crc"
                    return
            if self.pages == 0:
                if not flags & 2 or ns < 1 or seg[0] == 255 or ns != 1:
                    self.err = "first page"
                    return
                self.head = opus_head(bytes(mv[p + 27 + ns:p + size]))
                if self.head is None:
                    self.err = "not opus"
                    return
                self.serial = serial
            elif serial != self.serial or flags & 2:
                self.err = "streams"                     # chained or multiplexed
                return
            if self.eos:
                self.err = "after eos"
                return
            if flags & 1 and flags & 4 == 0 and self.pages == 0:
                self.err = "first page"
                return
            self.eos = bool(flags & 4)
            if self.hdr_end is None:
                self.packets_done += sum(1 for s in seg if s < 255)
                if self.packets_done >= 2:
                    self.hdr_end = p + size
            elif self.open_end is None:
                self.open_end = p + size
            if gp != -1:
                self.granule = gp
            self.pages += 1
            self.off = p + size

    def audio_s(self):
        """seconds of audio known to exist (granule of the last complete page minus pre-skip), or 0"""
        if self.head is None or self.granule < 0:
            return 0.0
        return max(0, self.granule - self.head["pre_skip"]) / 48000

    def ok(self, size):
        return None if self.err is None and self.pages > 0 and self.off == size else (self.err or "incomplete")


def _toc_fs(toc):
    cfg = toc >> 3
    return max(480, 960 * (cfg & 3)) if cfg < 12 else (480 << (cfg & 1)) if cfg < 16 else (120 << (cfg & 3))


_TOC_FS = [_toc_fs(t) for t in range(256)]
_TOC_MODE = ["S" if t >> 3 < 12 else "H" if t >> 3 < 16 else "C" for t in range(256)]


def opus_dur(b):
    """samples at 48 kHz of an Opus packet from its TOC (RFC 6716 3.1; FFmpeg oggparseopus.c opus_duration); -1 if
    invalid"""
    toc = b[0]
    cnt = toc & 3
    if cnt == 3:
        if len(b) < 2:
            return -1
        return _TOC_FS[toc] * (b[1] & 0x3F)
    return _TOC_FS[toc] * (2 if cnt else 1)


def opus_mode(b):
    """"S" SILK-only, "H" hybrid, "C" CELT-only (from the TOC configuration number, RFC 6716 3.1)"""
    return _TOC_MODE[b[0]]


class GrowReader:
    """A non-seekable file object over a growing file (FFmpeg reads it as a stream: no seek to the end). read() blocks
    until bytes beyond the position are valid or the input is complete. Valid bytes are set by update(avail, end) (from
    another thread). Every byte read passes through `scan` (OggScan) unless it is None."""

    def __init__(self, path, scan=None):
        self.fd = os.open(path, os.O_RDONLY)
        self.pos, self.avail, self.end = 0, 0, False
        self.cv = threading.Condition()
        self.stopped = False
        self.scan = scan
        self.mm, self.mm_n = None, 0

    def update(self, avail, end=False):
        with self.cv:
            self.avail = max(self.avail, avail)
            if end:
                self.avail, self.end = avail, True
            self.cv.notify_all()

    def stop(self):
        with self.cv:
            self.stopped = True
            self.cv.notify_all()

    def read(self, n=-1):
        with self.cv:
            while self.pos >= self.avail and not self.end and not self.stopped:
                self.cv.wait()
            if self.stopped:
                raise RuntimeError("input stopped")
            a = self.avail
        k = a - self.pos if n is None or n < 0 else min(n, a - self.pos)
        if k <= 0:
            return b""
        b = os.pread(self.fd, k, self.pos)
        self.pos += len(b)
        if self.scan is not None and self.scan.err is None:
            self._scan()
        return b

    def _scan(self):
        if self.pos > self.mm_n:                          # (the memfd only grows; remap when the reader passed the map)
            if self.mm is not None:
                self.mm.close()
            self.mm_n = os.fstat(self.fd).st_size
            self.mm = mmap.mmap(self.fd, self.mm_n, prot=mmap.PROT_READ) if self.mm_n else None
        if self.mm is not None:
            self.scan.feed(memoryview(self.mm)[:self.pos])

    def close(self):
        if self.mm is not None:
            try:
                self.mm.close()
            except BufferError:
                pass
            self.mm = None
        os.close(self.fd)


# Parallel decoding of mono Ogg Opus. FFmpeg's Opus decoder (libavcodec/opus/dec.c, FFmpeg 9.0.2) keeps state across
# packets, but a CELT-only packet flushes the SILK decoder (ff_silk_flush: every SILK frame field is zeroed, as at
# init) and closes the SILK resampler, and a SILK-only packet flushes the CELT decoder (ff_celt_flush) after any
# redundancy frame. So after a CELT-only packet P that follows a SILK-only packet Q, the decoder's state is a function
# of Q and P alone: SILK flushed, resampler closed (swr_init resets it completely on the next SILK packet), delayed
# samples 0, CELT state = flushed state + Q's redundancy frame + P. (Not reset by the flush: the CELT post-filter
# periods; they are only ever used multiplied by a zero gain, which can change at most the sign of an exact zero.)
# A fresh decoder fed Q and P therefore continues bit for bit like the sequential one from the packet after P on
# (checked on every such point of the test files, to the end of the file). The output count up to P is the sum of the
# packets' TOC durations minus the pre-skip (no delayed SILK samples after P), so positions are known without decoding.
# Pieces end at such points; workers (processes) decode them with the two packets before as pre-roll and resample
# them; the 48 kHz -> 16 kHz resampler is a fixed FIR at an exact 3:1 ratio, so a piece's 16 kHz output from
# ceil(B / 3) + OPUS_D on (B = its first 48 kHz sample) does not depend on where its resampler started, and the
# previous piece's worker, which decodes OPUS_K packets past its end anyway (the guard below), covers the samples up
# to there. Guard at every boundary: the previous worker's decode of the next piece's first OPUS_K packets must equal
# the next worker's bit for bit, and each worker's sample count must equal the TOC count; on any mismatch, worker
# error, or demuxer error the samples from that boundary on come from the plain sequential path (Source._pyav on the
# same input, decoded again from the start), which also raises exactly the errors the plain path raises.
OPUS_K = 50                     # guard: packets decoded by both workers at a boundary
OPUS_D = 32                     # 16 kHz samples after ceil(B / 3) still influenced by a resampler start (17 needed)
OPUS_PIECE_S = 30.0             # target piece length (audio seconds; a piece ends at the next possible point)
OPUS_FIRST_S = 1.0              # the first piece (time to the first samples); then twice the previous, up to OPUS_PIECE_S
OPUS_HOLD_S = 0.0               # audio the head hands on before the workers may start (they also start once the first
                                # VAD region is known, go()). 0: at once. Measured 2026-12-15 against 90 (workers held
                                # back so that the first window comes as fast as on the plain path): at once the first
                                # window is up to 15 ms later on some streams, but the response comes 0.05 - 0.12 s
                                # sooner on every stream that has cut points and equally fast on those that have none
OPUS_PROBE_S = 60.0             # no cut point within this much audio: the head decodes the whole stream (plain path)
OPUS_REPL_S = 3.0               # Opus jobs: the replacement decoder process starts when decoding ends, at most this late
OPUS_SWITCH_S = 0.0005          # the decoder process's GIL switch interval while the parallel path runs (default 5 ms:
                                # the demuxing thread would hold back the threads that move the pieces' results)


OPUS_STALL_S = 30.0             # a worker with a piece outstanding (or the planner, once the whole input is there) that has
                                # used no CPU time and sent nothing for this long is taken as stopped: the parallel path
                                # gives up (the plain path from the start, same samples). A worker's piece never waits for
                                # upload bytes (its packets come with it), so a slow upload cannot set it off; a slow or
                                # starved worker uses CPU time, so it cannot either


class _Truncated(EOFError):
    """a record pipe ended inside a record (its writer died or stopped writing in the middle)"""


def _wall(f, b):
    """all of b to the file object f: a raw (unbuffered) pipe may take only a part, then the rest is written again;
    nothing taken is an error (never a silently shorter record)"""
    mv = memoryview(b).cast("B")
    while len(mv):
        k = f.write(mv)
        if k is None or k <= 0:
            raise OSError(f"short write ({k})")
        mv = mv[k:]


def _wrec(f, kind, body):
    _wall(f, kind + struct.pack("<Q", len(body)))
    _wall(f, body)


def _rrec(fd):
    """(kind, body bytes) from a pipe fd, or (None, None) at EOF before a record; _Truncated at EOF inside one"""
    h = _readn(fd, 9)
    if h is None:
        return None, None
    n = struct.unpack("<Q", h[1:])[0]
    b = _readn(fd, n) if n else b""
    if b is None:
        raise _Truncated(f"record {h[:1]!r}: end of the pipe before its {n} bytes")
    return h[:1], b


def _readn(fd, n):
    """exactly n bytes; None at EOF before the first byte; _Truncated at EOF after a part"""
    buf = bytearray(n)
    mv, got = memoryview(buf), 0
    while got < n:
        k = os.readv(fd, [mv[got:]])
        if k == 0:
            if got:
                raise _Truncated(f"end of the pipe after {got} of {n} bytes")
            return None
        got += k
    return bytes(buf)


def _cpu_ticks(pid):
    """user + system CPU time (clock ticks) of a process, or None if it is gone"""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            s = f.read()
        x = s[s.rindex(b")") + 2:].split()
        return int(x[11]) + int(x[12])
    except (OSError, ValueError, IndexError):
        return None


def _pack_packets(pk):
    """[(bytes, [(sd type index, sd bytes)])] -> blob"""
    out = []
    for b, sds in pk:
        out.append(struct.pack("<IB", len(b), len(sds)))
        for t, d in sds:
            out.append(struct.pack("<BI", t, len(d)))
            out.append(d)
        out.append(b)
    return b"".join(out)


def _unpack_packets(blob):
    from av.packet import PacketSideData  # noqa
    pk, p = [], 0
    while p < len(blob):
        n, ns = struct.unpack_from("<IB", blob, p)
        p += 5
        sds = []
        for _ in range(ns):
            t, m = struct.unpack_from("<BI", blob, p)
            p += 5
            sds.append((t, blob[p:p + m]))
            p += m
        pk.append((blob[p:p + n], sds))
        p += n
    return pk


def _mkpacket(b, sds):
    # av.Packet(len) is av_new_packet (zeroed padding after the data, as the demuxer's packets have: the range
    # decoder reads past the end); av.Packet(bytes) would point at the bytes object without padding
    p = av.Packet(len(b))
    p.update(b)
    for t, d in sds:
        from av.packet import PacketSideData
        sd = PacketSideData(t, len(d))
        memoryview(sd).cast("B")[:] = d
        p.set_sidedata(sd)
    return p


def _sd_list(p):
    return [(_sd_type(s.data_type), bytes(s)) for s in p.iter_sidedata()]


def _opus_worker():
    """worker process (decode_fast.py --opus-worker): H header pages once, then tasks T (JSON) + P (packets); answers
    per task: (a streamed piece: s records, 16 kHz float32 as it is resampled) R (JSON) + S (the rest of the piece's
    16 kHz float32) + G (48 kHz output of the first OPUS_K kept packets) + O (of the OPUS_K packets past the piece)"""
    import io
    fd, out = sys.stdin.buffer.fileno(), sys.stdout.buffer
    k, hdr = _rrec(fd)
    if k != b"H":
        return
    while True:
        k, tb = _rrec(fd)
        if k is None:
            return
        t = json.loads(tb)
        k, blob = _rrec(fd)
        if k is None:
            return
        res, S, G, O = dict(j=t["j"]), b"", b"", b""
        try:
            B0, B1, j, last = t["B0"], t["B1"], t["j"], t["last"]
            s0 = (-B0) % 3 if j else 0                   # resampler start: a 48 kHz index divisible by 3
            first = (B0 + s0) // 3                       # global 16 kHz index of its first output
            M0 = 0 if j == 0 else first + t["D"]
            M1 = None if last else (B1 + (-B1) % 3) // 3 + t["D"]
            stream = bool(t.get("stream"))
            rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
            outs, ny, sent = [], 0, 0                    # resampled so far (list, total), streamed so far
            unsent = []                                  # (a streamed piece) output from `sent` on

            def resample(fr):
                nonlocal ny
                for x in (rs.resample(fr) if fr is not None else rs.resample(None)):
                    a = x.to_ndarray().reshape(-1)
                    outs.append(a)
                    if stream:
                        unsent.append(a)
                    ny += len(a)

            def pump(final=False):
                """the FIFO in 1-s frames into the resampler (the resampler is slow on very large frames; its output
                does not depend on the framing); a streamed piece sends what is final"""
                nonlocal sent
                while fifo.samples >= 48000 or (final and fifo.samples):
                    fr = fifo.read(min(48000, fifo.samples))
                    fr.pts = None
                    resample(fr)
                if stream:
                    hi = ny if M1 is None else min(ny, M1 - first)
                    lo = max(sent, M0 - first)
                    if hi - lo >= SR or (final and hi > lo):
                        u = np.concatenate(unsent) if len(unsent) > 1 else unsent[0]      # output [sent, ny)
                        _wrec(out, b"s", np.ascontiguousarray(u[lo - sent:hi - sent], np.float32).tobytes())
                        out.flush()
                        unsent[:] = [u[hi - sent:]]
                        sent = hi

            with av.open(io.BytesIO(hdr), format="ogg") as c:
                cc = c.streams.audio[0].codec_context
                pk = _unpack_packets(blob)
                npre, nkeep, K = t["pre"], t["keep"], t["K"]
                fifo = av.AudioFifo()
                n48, g, o, skip = 0, [], [], s0
                for i, (b, sds) in enumerate(pk):
                    frs = cc.decode(_mkpacket(b, sds))
                    if i < npre:
                        continue
                    if i < npre + nkeep:
                        if i < npre + K:
                            g += [f.to_ndarray().reshape(-1) for f in frs]
                        for f in frs:
                            n48 += f.samples
                    else:
                        o += [f.to_ndarray().reshape(-1) for f in frs]
                    for f in frs:
                        f.pts = None
                        fifo.write(f)
                    if skip and fifo.samples >= skip:
                        fifo.read(skip)
                        skip = 0
                    if not skip:
                        pump()
                if last:
                    for f in cc.decode(None):
                        if nkeep < K:
                            g.append(f.to_ndarray().reshape(-1))
                        n48 += f.samples
                        f.pts = None
                        fifo.write(f)
            res["n48"] = n48
            if B1 is not None and B0 + n48 != B1:
                raise ValueError(f"count {n48} != {B1 - B0}")
            if skip:
                raise ValueError("piece shorter than the resampler offset")
            pump(final=True)
            if last:
                resample(None)
                if stream:
                    pump(final=True)
            y = np.concatenate(outs) if outs else np.zeros(0, np.float32)
            if M1 is not None and first + ny < M1:
                raise ValueError("resampler output short")
            y = y[max(sent, M0 - first):(None if M1 is None else M1 - first)]
            res["M0"] = M0
            res["sent"] = max(0, sent - (M0 - first))     # samples of the piece already streamed
            S = np.ascontiguousarray(y, np.float32).tobytes()
            G = np.concatenate(g).astype(np.float32).tobytes() if g else b""
            O = np.concatenate(o).astype(np.float32).tobytes() if o else b""
        except BaseException as e:  # noqa
            res["err"] = f"{type(e).__name__}: {e}"[:300]
        _wrec(out, b"R", json.dumps(res).encode())
        _wrec(out, b"S", S)
        _wrec(out, b"G", G)
        _wrec(out, b"O", O)
        out.flush()


_owarm, _owarm_lock = [], threading.Lock()
_pwarm = []                     # a ready planner process


def _ospawn(role="--opus-worker"):
    p = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), role] + ([TAG] if TAG else []),
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, bufsize=0, close_fds=True)
    try:
        import fcntl
        fcntl.fcntl(p.stdout.fileno(), 1031, 1 << 20)
        fcntl.fcntl(p.stdin.fileno(), 1031, 1 << 20)
    except OSError:
        pass
    return p


def oprestart(n):
    """keep n opus worker processes and one planner process ready (imports done)"""
    with _owarm_lock:
        _owarm[:] = [p for p in _owarm if p.poll() is None]
        while len(_owarm) < n:
            _owarm.append(_ospawn())
        _pwarm[:] = [p for p in _pwarm if p.poll() is None]
        if not _pwarm:
            _pwarm.append(_ospawn("--opus-planner"))


def _otake(n):
    with _owarm_lock:
        ps = []
        while _owarm and len(ps) < n:
            q = _owarm.pop()
            if q.poll() is None:
                ps.append(q)
            else:
                q.wait()
    while len(ps) < n:
        ps.append(_ospawn())
    _olive.extend(ps)
    return ps


def _ptake():
    with _owarm_lock:
        p = None
        while _pwarm and p is None:
            q = _pwarm.pop()
            if q.poll() is None:
                p = q
            else:
                q.wait()
    if p is None:
        p = _ospawn("--opus-planner")
    _olive.append(p)
    return p


_olive = []                     # worker processes in use (ended and reaped by OpusPar.close, or by _oreap at exit)


def _oreap():
    """end and reap this decoder process's worker processes (ready and in use): at exit and on SIGTERM"""
    for p in list(_owarm) + list(_pwarm) + list(_olive):
        try:
            p.kill()
        except OSError:
            pass
    for p in list(_owarm) + list(_pwarm) + list(_olive):
        try:
            p.wait(5.0)
        except Exception:  # noqa
            pass


class _Fallback(Exception):
    pass


def _sd_type(name):
    from av.packet import packet_sidedata_type_from_literal
    return packet_sidedata_type_from_literal(name)


# side data that makes the parallel path give up (the decoder would be re-initialised)
BAD_SD = {_sd_type("new_extradata"), _sd_type("param_change")}


def _plan_pieces(c, pre_skip, emit, probe_s, first_s=None, piece_s=None):
    """demux the stream and cut it into pieces (see above): emit(task, packets blob) per piece j = 1, 2, ... (j = 0 is
    the head, decoded by the decoder process itself; the first cut ends it). Returns the number of pieces incl. the
    head; 1 when no cut is found within probe_s seconds of audio (the head decodes everything). Raises _Fallback."""
    st = c.streams.audio[0]
    pk, mode, dur = [], [], []                   # all packets so far: (bytes, side data), mode, 48 kHz samples
    a, B0, npre_a = 0, 0, 0                      # open piece: first kept packet, its first 48 kHz sample, pre-roll
    pos, acc = 0, 0                              # samples of packets [0, i] / [a, i] (TOC durations)
    first_s = OPUS_FIRST_S if first_s is None else first_s
    piece_s = OPUS_PIECE_S if piece_s is None else piece_s
    tgt = first_s * 48000
    pending = None                               # cut piece (a, P, B0, B1, npre) waiting for OPUS_K packets after P
    j = 1

    def dispatch(a_, end, B0_, B1_, last, npre):
        nonlocal j
        idx = list(range(a_ - npre, end + 1 + (0 if last else OPUS_K)))
        emit(dict(j=j, a=a_, pre=npre, keep=end + 1 - a_, last=last, K=OPUS_K, B0=B0_, B1=B1_, D=OPUS_D),
             _pack_packets([pk[i] for i in idx]))
        j += 1

    empty = False
    for p in c.demux(st):
        if not p.size:                           # (the demuxer's flush packet at the end)
            empty = True
            continue
        if empty:
            raise _Fallback("empty packet")
        b = bytes(p)
        sds = _sd_list(p)
        d = opus_dur(b)
        if d <= 0 or any(t in BAD_SD for t, _ in sds):
            raise _Fallback("packet")
        if pk and pk[-1][1] and len(pk) > 1:     # side data only on the first and the last packet
            raise _Fallback("side data")         # (start / end trimming; elsewhere: e.g. a chained stream)
        pk.append((b, sds))
        mode.append(opus_mode(b))
        dur.append(d)
        i = len(pk) - 1
        pos += d
        acc += d
        if a == 0 and pos > probe_s * 48000:
            return 1                             # no cut: the head alone (the plain path)
        if pending is not None and i >= pending[1] + OPUS_K:
            dispatch(*pending[:4], False, pending[4])
            pending = None
        # a cut after packet i: P = i CELT-only after Q = i - 1 SILK-only, both code 0, at least 3 bytes, no side
        # data; a piece keeps at least OPUS_K packets (the guard's overlap lies inside it)
        if not (pending is None and i >= 1 and acc >= tgt and mode[i] == "C" and mode[i - 1] == "S"
                and b[0] & 3 == 0 and pk[i - 1][0][0] & 3 == 0 and len(b) >= 3 and len(pk[i - 1][0]) >= 3
                and not sds and not pk[i - 1][1] and (a == 0 or i + 1 - a >= OPUS_K)):
            continue
        B1 = pos - pre_skip
        # the next piece's pre-roll: the packets up to i, at least two (Q, P), covering the pre-skip (a fresh decoder
        # drops that many samples first) with one frame to spare
        npre, s = 0, 0
        while (npre < 2 or s < pre_skip + 960) and i - npre >= 0:
            s += dur[i - npre]
            npre += 1
        if B1 <= B0 or npre < 2 or s < pre_skip + 960:
            continue
        if a > 0:
            pending = (a, i, B0, B1, npre_a)
        a, B0, npre_a, acc, tgt = i + 1, B1, npre, 0, min(2 * tgt, piece_s * 48000)
    # end of the stream: a cut piece with fewer than OPUS_K packets after it runs to the end
    if pending is not None:
        dispatch(pending[0], len(pk) - 1, pending[2], None, True, pending[4])
    elif a > 0 and len(pk) - a >= OPUS_K:
        dispatch(a, len(pk) - 1, B0, None, True, npre_a)
    return j


def _opus_planner():
    """planner process (decode_fast.py --opus-planner), one job: stdin one JSON line {path, pre_skip, probe_s[, grow,
    avail, end]}, for "grow" then lines {avail, end}; stdout: per piece T (task JSON) + P (packets), at the end Z
    (JSON {n}) or F (JSON {why})"""
    out = sys.stdout.buffer
    line = sys.stdin.buffer.readline()
    if not line:
        return
    m = json.loads(line)
    try:
        if m.get("grow"):
            rd = GrowReader(m["path"], None)
            rd.update(int(m.get("avail", 0)), bool(m.get("end", False)))

            def ctl():
                for ln in sys.stdin.buffer:
                    try:
                        x = json.loads(ln)
                    except ValueError:
                        continue
                    rd.update(int(x["avail"]), bool(x.get("end")))
                rd.stop()
            threading.Thread(target=ctl, daemon=True, name="planner-ctl").start()
            src = rd
        else:
            src = open(m["path"], "rb")

        def emit(t, blob):
            _wrec(out, b"T", json.dumps(t).encode())
            _wrec(out, b"P", blob)
            out.flush()
        with av.open(src, mode="r") as c:
            n = _plan_pieces(c, m["pre_skip"], emit, m["probe_s"], m.get("first_s"), m.get("piece_s"))
        _wrec(out, b"Z", json.dumps(dict(n=n)).encode())
    except _Fallback as e:
        _wrec(out, b"F", json.dumps(dict(why=f"demux: {e}")).encode())
    except BaseException as e:  # noqa
        _wrec(out, b"F", json.dumps(dict(why=f"demux: {type(e).__name__}")).encode())
    out.flush()


class OpusPar:
    """Parallel decoding of a mono Ogg Opus stream (see above). c: the open container (seekable on a complete file, or
    on a GrowReader); hdr: the Ogg header pages and the first data page (bytes up to OggScan.open_end: the workers
    open it to get a decoder set up exactly as the demuxer sets it up); job: the planner's job line (path, grow);
    seq(): a fresh generator of the plain path's chunks (Source._pyav on a new container over the same input) for the
    fallback.

    The head: this process decodes the stream from its start with the plain path's own code (Source._pyav on this
    container: same demuxer, decoder, resampler framing and chunks), so the first samples come as on the plain path.
    A planner process demuxes the same input on its own, finds the cut points and sends the pieces after them, which
    go on to the worker processes. When the head reaches a cut whose piece a worker has already finished, it decodes
    the guard's OPUS_K packets past the cut, hands on its samples up to the cut, and the pieces' samples follow. No
    cut within OPUS_PROBE_S of audio: the planner ends, and the head decodes the stream as the plain path does."""

    def __init__(self, c, hdr, pre_skip, seq, workers, job):
        self.c, self.hdr, self.pre_skip, self.seq, self.W, self.job = c, hdr, pre_skip, seq, workers, job
        self.cv = threading.Condition()
        self.res = {}                                    # j -> (R dict, S, G, O)
        self.n_pieces = None                             # pieces incl. the head (j = 0), when the planner has ended
        self.fail = None                                 # why the parallel path stopped (fallback)
        self.procs, self.q = [], [queue.Queue() for _ in range(workers)]
        self.planner = None
        self.stats = dict(pieces=0, fallback=None)
        self.cuts = {}                                   # last packet of the head if it stops there -> (piece, M0)
        self.stop = None                                 # (that packet, the piece, its first 16 kHz sample)
        self.head_o = []                                 # the head's 48 kHz frames of the OPUS_K packets after it
        self._hstop = threading.Event()
        self.ctl_lock = threading.Lock()
        self.force_stop = None                           # (tests) stop at the first cut of a piece >= this, done or not
        self.max_cut = -1                                # the last cut known
        self.held = threading.Event()                    # the head has handed on OPUS_HOLD_S (or the job is closing)
        self.head_pos = 0                                # samples the head has handed on
        self.hold_s = None                               # (tests) OPUS_HOLD_S for this job
        self.stall_s = None                              # (tests) OPUS_STALL_S for this job
        # per worker (under cv): tasks sent, results received, its input closed by _send (an end of its output before
        # that, or with tasks outstanding, is a failure); progress marks for the stall check
        self.sent, self.got, self.sin_closed = [0] * workers, [0] * workers, [False] * workers
        self.p_recs = 0                                  # planner records received
        self.marks = {}

    def go(self):
        if not self.held.is_set():
            self.stats["go_at_s"] = round(self.head_pos / SR, 1)
            self.held.set()

    def close(self):
        with self.ctl_lock:                              # (_pread takes the planner and the workers under it)
            self._hstop.set()
            self.held.set()
            ps = self.procs + ([self.planner] if self.planner is not None else [])
            self.procs, self.planner = [], None
        for p in ps:
            try:
                p.kill()
            except OSError:
                pass
            p.wait()
            try:
                _olive.remove(p)
            except ValueError:
                pass

    def _stop(self, why):
        with self.cv:
            if self.fail is None:
                self.fail = why
            self.cv.notify_all()

    def ctl(self, line):
        """(grow) an avail / end line for the planner (before it runs: kept for its job line)"""
        with self.ctl_lock:
            x = json.loads(line)
            self.job.update(avail=int(x["avail"]), end=bool(x.get("end")))
            pl = self.planner
            if pl is not None:
                try:
                    pl.stdin.write(line)
                    pl.stdin.flush()
                except (OSError, ValueError):
                    pass

    # ---- the planner's pieces -> the workers (thread) ---------------------------------------------------------
    def _pread(self):
        """(thread) once the workers may start (held): the planner, its pieces -> the workers. Until then the head is
        the only work of this job, as on the plain path."""
        started, nq = False, 0
        try:
            self.held.wait()
            with self.ctl_lock:
                if self._hstop.is_set():
                    return
                sys.setswitchinterval(OPUS_SWITCH_S)
                pl = _ptake()
                self.planner = pl
                pl.stdin.write((json.dumps(dict(self.job, pre_skip=self.pre_skip, probe_s=OPUS_PROBE_S,
                                                first_s=OPUS_FIRST_S, piece_s=OPUS_PIECE_S)) + "\n").encode())
                pl.stdin.flush()
            fd = pl.stdout.fileno()
            while True:
                k, r = _rrec(fd)
                if k is None:
                    raise RuntimeError("planner ended")
                self.p_recs += 1
                if k == b"T":
                    t = json.loads(r)
                    _, blob = _rrec(fd)
                    if blob is None:
                        raise RuntimeError("planner ended")
                    self.p_recs += 1
                    if not started:
                        with self.ctl_lock:
                            if self._hstop.is_set():
                                return
                            self.procs = procs = _otake(self.W)
                        for w in range(self.W):
                            threading.Thread(target=self._send, args=(w, procs[w]), daemon=True,
                                             name=f"opus-send{w}").start()
                            threading.Thread(target=self._recv, args=(w, procs[w]), daemon=True,
                                             name=f"opus-recv{w}").start()
                        started = True
                    if self.stop is None:
                        B0 = t["B0"]
                        self.cuts[t["a"] - 1] = (t["j"], (B0 + (-B0) % 3) // 3 + OPUS_D)
                        self.max_cut = t["a"] - 1
                    self.stats["pieces_planned"] = t["j"] + 1
                    if self.force_stop is None and t["B0"] // 3 + SR < self.head_pos:
                        self.stats["pieces_behind"] = self.stats.get("pieces_behind", 0) + 1
                        continue                         # the head is past its start: it cannot stop at its cut
                    self.q[nq % self.W].put((t, blob))
                    nq += 1
                elif k == b"Z":
                    with self.cv:
                        self.n_pieces = json.loads(r)["n"]
                        self.cv.notify_all()
                    return
                else:
                    self._stop(json.loads(r)["why"] if k == b"F" else "planner record")
                    return
        except BaseException as e:  # noqa
            self._stop(f"planner: {type(e).__name__}")
        finally:
            for q in self.q:
                q.put(None)

    # ---- the head: the plain path's frames, with the packet count -----------------------------------------------
    def _head_frames(self):
        """the frames of c.decode(st) (= demux + decode per packet), decoded in a thread as Source._frames does it;
        once a stop is chosen: up to the stop packet + OPUS_K, whose frames are kept for the guard"""
        q, hs = queue.Queue(16), self._hstop

        def put(x):
            while not hs.is_set():
                try:
                    q.put(x, timeout=0.5)
                    return True
                except queue.Full:
                    pass
            return False

        def run():
            try:
                h, batch, stp, cuts = 0, [], None, self.cuts
                st = self.c.streams.audio[0]
                for p in self.c.demux(st):
                    if hs.is_set():
                        return
                    if self.fail is not None:            # the fallback takes over after the samples so far: no
                        put(_Fallback("stopped"))        # end of stream here (the resampler would be flushed)
                        return
                    frs = p.decode()
                    if self.force_stop is not None and stp is None:     # (tests: wait until the cut at h is known)
                        while self.max_cut < h and self.n_pieces is None and self.fail is None and not hs.is_set():
                            time.sleep(0.0005)
                    if stp is not None:
                        if h > stp[0]:
                            self.head_o += [f.to_ndarray().reshape(-1) for f in frs]
                    elif h in cuts and (cuts[h][0] in self.res or (self.force_stop is not None
                                                                   and cuts[h][0] >= self.force_stop)):
                        stp = self.stop = (h,) + cuts[h]   # a worker has the piece after this cut: stop here
                    batch += frs
                    h += 1
                    if stp is not None and h > stp[0] + OPUS_K:
                        break
                    if len(batch) >= 16:
                        if not put(batch):
                            return
                        batch = []
                put(batch)
                put(None)
            except BaseException as e:  # noqa
                put(e)
        threading.Thread(target=run, daemon=True, name="opus-head").start()
        while True:
            b = q.get()
            if b is None:
                return
            if isinstance(b, BaseException):
                raise b
            yield from b

    # ---- workers ------------------------------------------------------------------------------------------------
    def _send(self, w, p):
        q = self.q[w]
        try:
            _wrec(p.stdin, b"H", self.hdr)
            while True:
                x = q.get()
                if x is None:
                    break
                t, blob = x
                with self.cv:
                    self.sent[w] += 1                    # (before the write: outstanding as soon as it may arrive)
                _wrec(p.stdin, b"T", json.dumps(t).encode())
                _wrec(p.stdin, b"P", blob)
            with self.cv:
                self.sin_closed[w] = True
            p.stdin.close()
        except (OSError, ValueError):
            self._stop("worker pipe")

    def _recv(self, w, p):
        fd = p.stdout.fileno()
        try:
            while True:
                k, r = _rrec(fd)
                if k is None:                            # its output ended: clean only after its input was closed
                    with self.cv:                        # and every task sent to it was answered
                        clean = self.sin_closed[w] and self.got[w] >= self.sent[w]
                    if not clean:
                        self._stop(f"worker {w} ended")
                    return
                _, S = _rrec(fd)
                _, G = _rrec(fd)
                _, O = _rrec(fd)
                if S is None or G is None or O is None:
                    raise RuntimeError("worker ended")
                r = json.loads(r)
                with self.cv:
                    self.got[w] += 1
                    self.res[r["j"]] = (r, S, G, O)
                    self.cv.notify_all()
        except BaseException:  # noqa  (also _Truncated: it ended inside a record)
            self._stop(f"worker {w} ended")

    def _stalled(self):
        """(under cv, while the consumer waits for a piece) the reason if a worker with tasks outstanding, or the planner
        once the whole input is there, has made no progress (no CPU time, no record) for OPUS_STALL_S; else None"""
        lim = OPUS_STALL_S if self.stall_s is None else self.stall_s
        now = time.monotonic()
        busy = [(f"worker {w}", p, self.sent[w] > self.got[w], (self.got[w], self.sent[w]))
                for w, p in enumerate(self.procs)]
        pl = self.planner
        if pl is not None:
            busy.append(("planner", pl, self.n_pieces is None and (not self.job.get("grow") or bool(self.job.get("end"))),
                         self.p_recs))
        for name, p, waits, recs in busy:
            mark = (p.pid, _cpu_ticks(p.pid), recs)
            last = self.marks.get(name)
            if not waits or last is None or last[0] != mark:
                self.marks[name] = (mark, now)
            elif now - last[1] > lim:
                return f"{name} stalled"
        return None

    def chunks(self):
        emitted = 0
        crc = 0                                          # CRC-32 of the samples handed on (checked on a fallback)
        try:
            threading.Thread(target=self._pread, daemon=True, name="opus-pread").start()
            # the head, as the plain path decodes it, capped at the stop once one is chosen
            head = Source.on_container(self.c)
            head._frames = self._head_frames
            hold = (OPUS_HOLD_S if self.hold_s is None else self.hold_s) * SR
            if hold <= 0 or self.force_stop is not None:
                self.held.set()
            try:
                for y in head._pyav():
                    stp = self.stop
                    if stp is not None and emitted + len(y) > stp[2]:
                        y = y[:max(0, stp[2] - emitted)]
                    if len(y):
                        crc = zlib.crc32(np.ascontiguousarray(y, np.float32), crc)
                        yield y
                        emitted += len(y)
                        self.head_pos = emitted
                        if emitted >= hold and not self.held.is_set():
                            self.stats["go_at_s"] = "hold"
                            self.held.set()
                if self.stop is None:                    # the head decoded the whole stream (the plain path)
                    self.stats["pieces"] = 1
                    return
            except Exception as e:  # noqa  (the plain path raises it again, at the same sample)
                self._stop(f"head: {type(e).__name__}")
            stp = self.stop
            if self.fail is None and stp is not None and emitted != stp[2]:
                self._stop("head short")
            self.stats["pieces"] = 1
            if self.fail is None and stp is not None:
                j = stp[1]
                prev = (emitted, np.concatenate(self.head_o).astype(np.float32).tobytes() if self.head_o else b"")
                self.stats["head_stop"] = j
                while True:
                    with self.cv:
                        for k in [k for k in self.res if k < j]:     # pieces the head decoded itself
                            del self.res[k]
                        while not (self.fail is not None or (self.n_pieces is not None and j >= self.n_pieces)
                                   or j in self.res):
                            self.cv.wait(1.0)            # (a worker's end sets fail; a stopped one: _stalled)
                            if self.fail is None and j not in self.res:
                                why = self._stalled()
                                if why is not None:
                                    self.fail = why
                        if self.fail is not None or j not in self.res:
                            break                        # failed, or all pieces done
                        r, S, G, O = self.res.pop(j)
                    if r.get("err"):
                        self._stop(f"piece {j}: {r['err']}")
                        break
                    # guard: the previous decoder's output of this piece's first OPUS_K packets, and the position
                    if prev[1] != G:
                        self._stop(f"guard {j}")
                        break
                    if prev[0] != r["M0"]:
                        self._stop(f"position {j}")
                        break
                    y = np.frombuffer(S, np.float32)
                    if len(y):
                        crc = zlib.crc32(y, crc)
                        yield y
                        emitted += len(y)
                    prev = (r["M0"] + len(y), O)
                    self.stats["pieces"] += 1
                    j += 1
                if self.fail is None and (self.n_pieces is None or j < self.n_pieces):
                    self._stop("pieces missing")
            if self.fail is None:
                return
        finally:
            self.close()
            sys.setswitchinterval(0.005)
        # fallback: the plain path from the start, its samples from `emitted` on
        self.stats["fallback"] = self.fail
        print(f"decode_fast: opus parallel path stopped ({self.fail}); sequential from sample {emitted}",
              file=sys.stderr, flush=True)
        # the samples already handed on must be the plain path's: otherwise an error, never a mixture of the two
        skip, chk = emitted, 0
        for a in self.seq():
            if skip:
                k = min(skip, len(a))
                chk = zlib.crc32(np.ascontiguousarray(a[:k], np.float32), chk)
                skip -= k
                if skip == 0 and chk != crc:
                    raise RuntimeError(f"opus parallel path: the {emitted} samples handed on differ from the plain "
                                       "path's")
                if k == len(a):
                    continue
                a = a[k:]
            yield a
        if skip and emitted:
            raise RuntimeError(f"opus parallel path: {emitted} samples handed on, the plain path has fewer")


class GrowOgg:
    """Ogg Opus from a growing input (prep_helper grow jobs): the decoder process reads the upload memfd as a stream
    (GrowReader: FFmpeg does not seek to the end) up to the valid byte count, which a thread here forwards as it grows;
    mono streams take the parallel path. verify() at the end: the page scan of the whole file (OggScan, done in the
    decoder process as the bytes passed) must be clean and must have covered every byte, and FFmpeg's view of the
    complete file (seekable open, as Source does it) must give the same rate / channels / codec and pass the duration
    check; then the samples are the plain path's (see "Streaming" above). Raises NotStreamable when the first page is
    not an Ogg Opus BOS page."""

    def __init__(self, gin, path, threads=4, workers=0):
        self.gin, self.fpath, self.threads, self.workers = gin, path, threads, workers
        self.child, self.c, self.end_off = None, None, None
        sc, n = OggScan(), 4096
        while True:
            b = gin.read_at(0, n)
            sc = OggScan()
            sc.feed(b)
            if sc.err is not None or sc.head is not None or len(b) < n or n >= 1 << 20:
                break
            n <<= 2
        if sc.err is not None or sc.head is None:
            raise NotStreamable("not Ogg Opus")
        self.head = sc.head
        self.path = "opus-grow"
        self.meta = dict(in_rate=48000, in_channels=sc.head["channels"], codec="opus", est_s=None, path=self.path)

    _records = Source._records
    go = Source.go
    abort = Source.abort
    aborted = False
    opus_hold_s = None
    opus_stall_s = None

    def close(self):
        if self.child is not None:
            _end(self.child, term=True)
            self.child = None

    def chunks(self):
        gin = self.gin
        self.child = ch = _take(OPUS_REPL_S)
        if self.aborted:
            _abort(ch)
        with gin.cv:
            a0, e0 = gin.in_avail, gin.in_eof
        msg = dict(path=self.fpath, threads=self.threads, mode="opus", grow=True, workers=self.workers, avail=a0, end=e0)
        if self.opus_hold_s is not None:
            msg["hold_s"] = self.opus_hold_s
        if self.opus_stall_s is not None:
            msg["stall_s"] = self.opus_stall_s
        ch.stdin.write((json.dumps(msg) + "\n").encode())
        ch.stdin.flush()

        def fwd():                                       # the upload's growth -> the decoder process
            last, eof = a0, e0
            try:
                while not eof:
                    a = gin.wait(last + 1)
                    with gin.cv:
                        eof = gin.in_eof
                    if a > last or eof:
                        with _wlock(ch):
                            ch.stdin.write((json.dumps(dict(avail=a, end=eof)) + "\n").encode())
                            ch.stdin.flush()
                        last = a
            except Exception:  # noqa  (the job stopped, or the process ended: end it, and with it the read)
                try:
                    ch.terminate()                       # (it ends its workers; close() kills it if it does not)
                except OSError:
                    pass
        threading.Thread(target=fwd, daemon=True, name="opus-fwd").start()
        yield from self._records(ch)
        threading.Thread(target=prestart, daemon=True, name="decode-prestart").start()
        self.end_off = self.meta.get("consumed")

    def verify(self, f, max_s):
        meta = self.meta
        if meta.get("scan") is not None:
            return f"ogg {meta.get('scan')}"
        with self.gin.cv:
            size = self.gin.in_avail
        if self.end_off != size:
            return "length"
        try:
            f.seek(0)
            with av.open(f, mode="r") as c:
                if not c.streams.audio:
                    return "probe"
                st = c.streams.audio[0]
                cc = st.codec_context
                est = c.duration / 1e6 if c.duration else (float(st.duration * st.time_base) if st.duration else None)
                if c.format.name != "ogg" or len(c.streams) != 1:
                    return "format"
                if (cc.sample_rate, _channels(cc), cc.name) != (meta["in_rate"], meta["in_channels"], meta["codec"]):
                    return "header"
        except (av.error.FFmpegError, ValueError):
            return "probe"
        finally:
            f.seek(0)
        if est is not None and est > max_s * 1.01 + 1:
            return "limit"
        return None


def _f(fr):
    return np.frombuffer(fr.planes[0], np.float32, count=fr.samples)


def _s16(fr):
    return np.frombuffer(fr.planes[0], np.int16, count=fr.samples).astype(np.float32) * np.float32(2.0 ** -15)


def _s32(fr):
    return np.frombuffer(fr.planes[0], np.int32, count=fr.samples).astype(np.float32) * np.float32(2.0 ** -31)


# decoded mono 16 kHz frames: sample-wise conversion as swresample does it (exactness checked per format on test files)
FRAME_CONV = {"flt": _f, "fltp": _f, "s16": _s16, "s16p": _s16, "s32": _s32, "s32p": _s32}


def open_source(f, threads=4, proc=False, opus_workers=0):
    """proc=True: streams that need the resampler are decoded in a decoder process (path "pyav-proc"); mono Ogg Opus
    with opus_workers > 0 in parallel pieces (path "opus-par")."""
    return Source(f, threads, proc, opus_workers)


# ---- decoder processes ---------------------------------------------------------------------------------------------
_warm, _warm_lock = [], threading.Lock()
OPUS_W = 0                      # opus worker processes a decoder process keeps ready (prep_helper --opus-workers)
TAG = ""                        # put on the decoder processes' command line (the caller's tag: found by pkill -f)


def _spawn():
    p = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "--serve"] + ([TAG] if TAG else []) +
                         (["--opus-workers", str(OPUS_W)] if OPUS_W else []), stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=None, bufsize=0, close_fds=True)
    try:
        import fcntl
        fcntl.fcntl(p.stdout.fileno(), 1031, 1 << 20)          # F_SETPIPE_SZ: 1 MB pipe (fewer wake-ups)
    except OSError:
        pass
    return p


def _end(p, term=False):
    """term: SIGTERM first (a decoder process of an Opus job then ends its worker processes itself; killed, it would
    leave them to the container's PID 1, which may not reap them), SIGKILL if it has not ended after 2 s"""
    try:
        if term:
            p.terminate()
            try:
                p.wait(2.0)
                return
            except subprocess.TimeoutExpired:
                pass
        p.kill()
    except OSError:
        pass
    p.wait()


def _abort(p):
    """(a cancelled job, another thread) SIGTERM to a decoder process (an Opus job's process then ends and reaps its
    workers itself), SIGKILL if it has not ended 2 s later (e.g. stopped); the job thread's close() reaps it"""
    def run():
        try:
            p.terminate()
            try:
                p.wait(2.0)
            except subprocess.TimeoutExpired:
                p.kill()
        except OSError:
            pass
    threading.Thread(target=run, daemon=True, name="decode-abort").start()


def prestart():
    """keep one decoder process ready (imports done), so that a job does not wait for its start."""
    with _warm_lock:
        _warm[:] = [p for p in _warm if p.poll() is None]
        if not _warm:
            _warm.append(_spawn())


def _take(defer_s=None):
    """a ready decoder process; its replacement is started at once, or (defer_s) that many seconds later (the caller
    starts it earlier when its job's decoding has ended: a replacement starting up slows down a parallel Opus job)"""
    with _warm_lock:
        p = None
        while _warm and p is None:
            q = _warm.pop()
            p = q if q.poll() is None else None
    if p is None:
        p = _spawn()
    if defer_s is None:
        threading.Thread(target=prestart, daemon=True, name="decode-prestart").start()
    else:
        t = threading.Timer(defer_s, prestart)
        t.daemon = True
        t.start()
    return p


def _serve():
    """decoder process: one job per process. stdin: one JSON line {path, threads[, mode "opus", workers, grow, avail,
    end]}; for "grow" further lines {"avail": n, "end": bool} as the input grows; stdout: records kind (1 byte) + length
    (u64 LE) + body: M meta JSON, D float32 samples, E error JSON, Z end."""
    out = sys.stdout.buffer
    line = sys.stdin.buffer.readline()
    if not line:
        return
    m = json.loads(line)

    def put(kind, body):
        out.write(kind + struct.pack("<Q", len(body)))
        out.write(body)

    name = [None]
    try:
        if m.get("mode") == "opus":
            _serve_opus(m, put, name)
        else:
            with open(m["path"], "rb") as f:
                src = Source(f, m["threads"])
                name[0] = str(src.c.name) if src.path == "pyav" else None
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
            put(b"E", json.dumps(dict(cls=cls, msg=str(e), name=name[0])).encode())
        except BrokenPipeError:
            pass
    out.flush()


def is_opus_par(c):
    """a container the parallel path takes: Ogg with one stream, FFmpeg's Opus decoder, mono, channel mapping family 0"""
    try:
        if c.format.name != "ogg" or len(c.streams) != 1 or not c.streams.audio:
            return False
        cc = c.streams.audio[0].codec_context
        ed = bytes(cc.extradata or b"")
        return cc.name == "opus" and _channels(cc) == 1 and len(ed) >= 19 and ed[:8] == b"OpusHead" and ed[18] == 0
    except Exception:  # noqa
        return False


def _ogg_hdr(f):
    """(header page bytes, OpusHead dict) of a complete Ogg file (file object, seekable), or (None, None)"""
    sc, n = OggScan(), 1 << 16
    while n <= 1 << 24:
        f.seek(0)
        b = f.read(n)
        sc = OggScan()
        sc.feed(b, crc=False)
        if sc.open_end is not None or sc.err is not None or len(b) < n:
            break
        n <<= 2
    f.seek(0)
    if sc.open_end is None or sc.head is None:
        return None, None
    f.seek(0)
    h = f.read(sc.open_end)
    f.seek(0)
    return h, sc.head


def _serve_opus(m, put, name):
    """Ogg Opus in the decoder process: the complete file (seekable open, as the plain path) or a growing one
    (GrowReader: non-seekable; page structure scanned as it passes); mono -> OpusPar with m["workers"] workers,
    otherwise (or workers 0) the plain path's code on that container."""
    grow, W = bool(m.get("grow")), int(m.get("workers", 0))
    readers, state = [], dict(avail=int(m.get("avail", 0)), end=bool(m.get("end", False)))
    lock = threading.Lock()

    def reader(scan=None):
        r = GrowReader(m["path"], scan)
        with lock:
            readers.append(r)
            r.update(state["avail"], state["end"])
        return r

    def ctl():                                           # avail / end lines (grow) and the go line from the helper
        for ln in sys.stdin.buffer:
            try:
                x = json.loads(ln)
            except ValueError:
                continue
            if x.get("go"):
                with lock:
                    state["go"] = True
                    if ops:
                        ops[0].go()
                continue
            if not grow:
                continue
            with lock:
                state["avail"], state["end"] = int(x["avail"]), bool(x.get("end"))
                for r in readers:
                    r.update(state["avail"], state["end"])
                if ops:
                    ops[0].ctl(ln)
        with lock:                                       # the helper went away: end every wait
            for r in readers:
                r.stop()

    scan = OggScan() if grow else None
    files, ops = [], []
    threading.Thread(target=ctl, daemon=True, name="opus-ctl").start()
    if grow:
        rd = reader(scan)
        files.append(rd)
        c = av.open(rd, mode="r")
    else:
        f = open(m["path"], "rb")
        files.append(f)
        c = av.open(f, mode="r")
    name[0] = str(c.name)
    try:
        if not c.streams.audio:
            raise ValueError("no audio stream")

        def seq():
            if grow:
                r2 = reader()
                files.append(r2)
                c2 = av.open(r2, mode="r")
            else:
                f2 = open(m["path"], "rb")
                files.append(f2)
                c2 = av.open(f2, mode="r")
            s2 = Source.on_container(c2, m["threads"])
            try:
                yield from s2.chunks()
            finally:
                s2.close()

        op, stats = None, {}
        if W > 0 and is_opus_par(c):
            if grow:
                hdr = None
                if scan.open_end is not None:
                    hdr = os.pread(rd.fd, scan.open_end, 0)
                head = scan.head
            else:
                # a file object of its own (own offset): reading the header through f would move the position under
                # the open container c, whose next buffer refill would then read the file's start again
                with open(m["path"], "rb") as fh:
                    hdr, head = _ogg_hdr(fh)
            if hdr is not None and head is not None:
                job = dict(path=m["path"])
                with lock:
                    if grow:
                        job.update(grow=True, avail=state["avail"], end=state["end"])
                    op = OpusPar(c, hdr, head["pre_skip"], seq, W, job)
                    if m.get("hold_s") is not None:
                        op.hold_s = float(m["hold_s"])
                    if m.get("stall_s") is not None:
                        op.stall_s = float(m["stall_s"])
                    ops.append(op)
                    if state.get("go"):
                        op.go()
        if op is not None:
            gen = op.chunks()
        else:
            src = Source.on_container(c, m["threads"])
            gen = src.chunks()
        for a in gen:
            put(b"D", memoryview(np.ascontiguousarray(a, np.float32)).cast("B"))
        if grow and op is not None:
            # the head stops at its cut: the rest of the input passes the page scan here (verify() needs all of it)
            while rd.read(1 << 20):
                pass
        if op is not None:
            stats = dict(op.stats)
        meta = {"frames": "opus-par" if op is not None else src.meta.get("frames"), "opus": stats}
        if grow:
            meta.update(scan=scan.ok(rd.pos) if state["end"] and rd.pos == state["avail"] else "incomplete",
                        consumed=rd.pos, pages=scan.pages)
        put(b"M", json.dumps(meta).encode())
    finally:
        c.close()
        for x in files:
            try:
                x.close()
            except Exception:  # noqa
                pass


if __name__ == "__main__" and sys.argv[1:2] == ["--opus-worker"]:
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        _opus_worker()
    except _Truncated:                                  # its input ended inside a record (the decoder process went away)
        pass
elif __name__ == "__main__" and sys.argv[1:2] == ["--opus-planner"]:
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _opus_planner()
    os._exit(0)                                         # (a grow job's control thread may still wait on stdin)
elif __name__ == "__main__" and sys.argv[1:2] == ["--serve"]:
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # the caller ends it (pipe closed or killed; SIGTERM: default)
    TAG = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else ""
    if "--opus-workers" in sys.argv:
        OPUS_W = int(sys.argv[sys.argv.index("--opus-workers") + 1])
        if OPUS_W > 0:
            signal.signal(signal.SIGTERM, lambda *_: (_oreap(), os._exit(0)))
            oprestart(OPUS_W)
    _serve()
    try:
        sys.stdout.flush()
    except OSError:
        pass
    _oreap()
    os._exit(0)                                         # (a grow job's control thread may still wait on stdin)
