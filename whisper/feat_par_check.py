"""Host-only bit check: FastLogMel with FEAT_PAR=1 / FEAT_TAIL widths against the old code path (FEAT_PAR=0, 3000 frames).
usage: feat_par_check.py [clips per language, 0 = all]
Real clips of both sets, plus synthetic lengths: every L in 1..600, around every change of n (frames_needed) and
around the full-length fallback (N_SAMPLES - N_FFT) and 30 s."""
import sys, os, json
import numpy as np
import soundfile as sf
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import WhisperProcessor
from feat_fast import FastLogMel, N_FFT, HOP, N_SAMPLES
import fe_short

NC = int(sys.argv[1]) if len(sys.argv) > 1 else 0
proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo")
old = FastLogMel(proc.feature_extractor)
old.par = False
new = FastLogMel(proc.feature_extractor)
new.par = True
B = fe_short.buckets_from_env()
width = lambda n: fe_short.pick(B, n) or 3000


def check(a, tag):
    r = old(a)
    n = old.last_n
    for nw in (new,):
        f = nw(a)
        assert f.dtype == r.dtype and f.shape == r.shape and torch.equal(f.view(torch.int32), r.view(torch.int32)), (tag, len(a))
        g = nw(a, width=width)
        W = width(n) if n is not None else 3000
        assert nw.last_n == n and g.shape[-1] == W, (tag, g.shape, W)
        assert torch.equal(g.view(torch.int32), r[:, :, :W].view(torch.int32)), (tag, len(a))
    return n


stats = {}
for lang in ("ja", "en"):
    meta = json.load(open(f"/work/fleurs_{lang}/meta.json"))
    meta = meta[:NC] if NC else meta
    ns, ms, lens = [], [], []
    for r in meta:
        a = sf.read(f"/work/fleurs_{lang}/{r['file']}", dtype="float32")[0]
        n = check(a, r["file"])
        ns.append(n)
        lens.append(len(a))
        ms.append(width(n) if n is not None else 3000)
    print(f"{lang}: {len(meta)} clips equal; length {min(lens) / 16000:.2f} - {max(lens) / 16000:.2f} s; "
          f"full-length fallback (n None) {sum(n is None for n in ns)}; widths used {sorted(set(ms))}", flush=True)

rng = np.random.default_rng(0)
base = (rng.standard_normal(N_SAMPLES + 1000) * 0.1).astype(np.float32)
Ls = set(range(1, 601))
for k in range(1, 48):                      # n changes where na + 8 crosses a multiple of 64
    na = 64 * k - 8
    Lb = HOP * na - N_FFT // 2              # last L with that na
    Ls.update(range(Lb - 3, Lb + 4))
for c in (N_SAMPLES - N_FFT, N_SAMPLES):
    Ls.update(range(c - 3, c + 4))
Ls.update(range(N_SAMPLES + 1, N_SAMPLES + 4))
Ls = sorted(L for L in Ls if L >= 1)
nn = set()
for L in Ls:
    nn.add(check(base[:L].copy(), f"syn{L}"))
print(f"synthetic: {len(Ls)} lengths equal ({Ls[0]} .. {Ls[-1]} samples), n values {len(nn)} incl. None: {None in nn}", flush=True)
# a strided (non-contiguous) and a float64 input
check(base[:200000:2], "strided")
check(base[:150000].astype(np.float64), "f64")
print("strided / float64 inputs equal")
