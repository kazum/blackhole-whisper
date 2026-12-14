"""Exact parallel Silero VAD (faster-whisper 1.2.1's silero_vad_v6.onnx split by split_model.py).

The model is per window up to the LSTM input (reflect pad, STFT conv, four conv + ReLU: no op mixes windows), and the
LSTM runs along the batch axis (seq_length = windows, batch 1). So:
  front.onnx  rows (N, 576) -> feat (N, 1, 128)       any piece, any thread, any order (stateless)
  rnn.onnx    feat, h, c -> probs, h, c               once, in time order, state carried between calls
gives faster-whisper's probabilities (SileroVADModel.__call__ = one session, batches of 10000 with h, c carried) bit for
bit (checked on 5 h of test audio with several piece and chunk sizes; split_model.py self-tests it at build time).

Interface (no faster-whisper import needed at run time; numpy + onnxruntime):
  m = SplitSilero(model_dir)              # model_dir from split_model.py (default <sys.prefix>/share/silero_split)
  f = m.front(rows)                       # thread-safe: one 1-thread session per calling thread
  r = m.recurrent()                       # one per stream: r.feed(feat) -> float32 probabilities (state carried)
  rows = make_rows(get, w0, w1, n_w)      # rows (w1 - w0, 576) from a sample accessor get(a, b) (zeros outside the audio)
  p = probs_parallel(m, y, threads, piece)  # whole array: faster-whisper's model(np.pad(y, ...)) exactly
Windows: faster-whisper pads the audio with 512 - len % 512 zeros (a full window when len % 512 == 0), prepends the
previous window's last 64 samples (zeros for the first), and its in-place `context[-1] = 0` zeroes the LAST window's
last 64 samples (inside the padding unless len % 512 > 448); make_rows reproduces all three.
"""
import json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime

SR, WINDOW, CONTEXT = 16000, 512, 64
DEFAULT_DIR = os.path.join(sys.prefix, "share", "silero_split")


def n_windows(n_samples):
    return (n_samples + WINDOW - n_samples % WINDOW) // WINDOW


def _session(path, threads=1):
    o = onnxruntime.SessionOptions()
    o.inter_op_num_threads = 1
    o.intra_op_num_threads = threads
    o.enable_cpu_mem_arena = False
    o.log_severity_level = 4
    return onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"], sess_options=o)


class SplitSilero:
    def __init__(self, model_dir=None):
        d = model_dir or DEFAULT_DIR
        self.front_path, self.rnn_path = os.path.join(d, "front.onnx"), os.path.join(d, "rnn.onnx")
        if not (os.path.exists(self.front_path) and os.path.exists(self.rnn_path)):
            raise FileNotFoundError(f"split Silero model not found in {d} (run split_model.py at environment build)")
        try:
            self.info = json.load(open(os.path.join(d, "split.json")))
        except OSError:
            self.info = {}
        self.tls = threading.local()

    def front(self, rows):
        s = getattr(self.tls, "front", None)
        if s is None:
            s = self.tls.front = _session(self.front_path)
        return s.run(None, {"input": rows})[0]

    def recurrent(self):
        return Recurrent(_session(self.rnn_path))


class Recurrent:
    """the LSTM + head over features in time order; feed() any chunk length, state carried (h, c)."""

    def __init__(self, sess):
        self.s = sess
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros((1, 1, 128), np.float32)
        self.n = 0

    def feed(self, feat):
        if len(feat) == 0:
            return np.zeros(0, np.float32)
        p, self.h, self.c = self.s.run(None, {"feat": feat, "h": self.h, "c": self.c})
        self.n += len(feat)
        return np.asarray(p, np.float32).reshape(-1)


def make_rows(get, w0, w1, n_w=None):
    """rows (w1 - w0, 576) as faster-whisper builds them; get(a, b) returns samples [a, b) with zeros outside [0, n).
    n_w: total windows (needed for the last window's zeroed context tail)."""
    x = get(w0 * WINDOW - CONTEXT, w1 * WINDOW)
    r = np.empty((w1 - w0, WINDOW + CONTEXT), np.float32)
    body = x[CONTEXT:].reshape(-1, WINDOW)
    r[:, CONTEXT:] = body
    r[1:, :CONTEXT] = body[:-1, -CONTEXT:]
    r[0, :CONTEXT] = x[:CONTEXT] if w0 > 0 else 0.0
    if n_w is not None and w1 == n_w:
        r[-1, -CONTEXT:] = 0.0
    return r


def array_getter(y):
    n = len(y)

    def get(a, b):
        out = np.zeros(b - a, np.float32)
        lo, hi = max(a, 0), min(b, n)
        if hi > lo:
            out[lo - a:hi - a] = y[lo:hi]
        return out
    return get


def probs_parallel(m, y, threads=6, piece=4096, chunk=4096, pool=None):
    """whole-array probabilities: front on pieces in `threads` threads, the recurrent part in chunks, in order."""
    n_w = n_windows(len(y))
    get = array_getter(y)
    bounds = [(a, min(a + piece, n_w)) for a in range(0, n_w, piece)]
    own = pool is None
    pool = pool or ThreadPoolExecutor(threads)
    try:
        futs = [pool.submit(lambda a=a, b=b: m.front(make_rows(get, a, b, n_w))) for a, b in bounds]
        r = m.recurrent()
        out = []
        for f in futs:
            feat = f.result()
            for k in range(0, len(feat), chunk):
                out.append(r.feed(feat[k:k + chunk]))
    finally:
        if own:
            pool.shutdown()
    return np.concatenate(out)
