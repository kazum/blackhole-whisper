"""Host only: what the approximations of an own self-attention cost in the float model (everything else exact).

  python3 /work/sdpa_model_test.py [n clips per language] [variant ...]
The encoder's self-attention is replaced by:  w = f(q k^T - C);  out = (w @ v) / sum(w)   with
  exp      f = tt-metal's approximate exp (Schraudolph: 8 mantissa bits, piecewise linear in between), C = 28
  p8       + the weights stored in 8 bits (16 keys of a query share an exponent), rounded
  p8t      + the same, truncated
  v5t      + v cut to 5 significant bits (ONE multiplier pass over w @ v as it is)
  v5r      + v rounded to 5 significant bits (the producer rounds: one pass is then exact)
  k5t      + k cut to 5 significant bits (one pass over q k^T as it is)
  k5r      + k rounded to 5 significant bits
  qkv8     q, k, v stored in 8 bits (as today), exact softmax: the baseline every variant shares on the device
Prints the encoder output error against the exact model.
"""
import json, sys
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper import modeling_whisper as MW

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
names = sys.argv[2:] or ["qkv8", "exp", "exp+p8", "exp+p8t", "exp+p8+v5r", "exp+p8+v5t", "exp+p8+k5r", "exp+p8+k5t"]
REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32, attn_implementation="eager").eval()
enc = hf.model.encoder
C = 28.0
A_EXP, B_EXP = np.float32(256.0 * 1.4426950408889634), np.float32(32500.818359375)
BC = float(np.float32(B_EXP - A_EXP * np.float32(C)))


def exp_emu(s):
    i = torch.round(s * float(A_EXP) + BC).clamp(0, 32767).to(torch.int32)
    return torch.ldexp(1.0 + (i & 255).float() / 256.0, (i >> 8) - 127)


def bfp8(x, trunc=False):
    """8-bit block float: 16 values along the last axis share the exponent of their largest; 7-bit magnitudes"""
    sh = x.shape
    pad = (-sh[-1]) % 16
    y = torch.nn.functional.pad(x, (0, pad)).reshape(*sh[:-1], -1, 16)
    e = torch.frexp(y.abs().amax(-1, keepdim=True))[1]
    step = torch.ldexp(torch.ones((), dtype=x.dtype), e - 7)
    m = y / step
    m = (torch.trunc(m) if trunc else torch.round(m)).clamp(-127, 127)
    return (m * step).reshape(*sh[:-1], -1)[..., :sh[-1]]


def sig(x, nbits, trunc=False):
    m, e = torch.frexp(x)
    m = m * 2 ** nbits
    return torch.ldexp((torch.trunc(m) if trunc else torch.round(m)) / 2 ** nbits, e)


def make(name):
    f = set(name.split("+"))

    def attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
        assert scaling == 1.0 and attention_mask is None
        if module.is_decoder:
            w = torch.softmax(query @ key.transpose(2, 3), -1)
            return (w @ value).transpose(1, 2).contiguous(), w
        if "qkv8" in f or "exp" in f:                     # what the device stores
            query, key, value = bfp8(query), bfp8(key), bfp8(value)
        if "k5t" in f or "k5r" in f:
            key = sig(key, 5, "k5t" in f)
        if "v5t" in f or "v5r" in f:
            value = sig(value, 5, "v5t" in f)
        s = query @ key.transpose(2, 3)
        if "exp" not in f:
            w = torch.softmax(s, -1)
            return (w @ value).transpose(1, 2).contiguous(), w
        w = exp_emu(s - C)
        if "p8" in f or "p8t" in f:
            w = bfp8(w, "p8t" in f)
        out = (w @ value) / w.sum(-1, keepdim=True)
        return out.transpose(1, 2).contiguous(), w
    return attn


feats = []
for lang in ("ja", "en"):
    for m in json.load(open(f"/work/fleurs_{lang}/meta.json"))[:n]:
        audio, _ = sf.read(f"/work/fleurs_{lang}/{m['file']}", dtype="float32")
        feats.append(proc(audio, sampling_rate=16000, return_tensors="pt").input_features)
rel = lambda o, r: float((o - r).norm() / r.norm())
with torch.no_grad():
    ref = [enc(f).last_hidden_state[0].double() for f in feats]
    orig = MW.eager_attention_forward
    base = None
    for name in names:
        MW.eager_attention_forward = make(name)
        out = [enc(f).last_hidden_state[0].double() for f in feats]
        err = [rel(o, r) for o, r in zip(out, ref)]
        msg = f"SM {name:16s} encoder output err {100 * np.mean(err):6.3f}% (per clip {' '.join(f'{100 * e:.3f}' for e in err)})"
        if name == "qkv8":
            base = out
        elif base is not None:
            eb = [rel(o, b) for o, b in zip(out, base)]
            msg += f" | against qkv8: {100 * np.mean(eb):6.3f}%"
        print(msg, flush=True)
    MW.eager_attention_forward = orig
