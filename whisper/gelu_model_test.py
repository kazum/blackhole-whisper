"""Host only: what a GELU approximation in the encoder's fc1 costs in the float model (everything else exact).

  python3 /work/gelu_model_test.py [n clips per language]
Encoder output error (relative, against the exact GELU) and frame pcc for: the tanh form, the first degree-7 fit of
kernels/gelu_r7i.h (constant -r(T) below -T), the same with the bump cut to zero beyond T, and fits whose bump ends at T.
"""
import json, sys
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
enc = hf.model.encoder
OLD = [-4.963073372e-01, 3.697790869e-01, 7.843405715e-02, -1.678369741e-01, 6.862242212e-02, -1.208496094e-02, 8.087158203e-04]


def powform(q, T, k):
    """relu(x) - a q(a)^(2^k), a = min(|x|, T), evaluated in float32 like the SFPU (gelu_fit5.py)"""
    def f(x):
        a = x.abs().clamp(max=T)
        h = torch.full_like(a, q[-1])
        for c in q[-2::-1]:
            h = h * a + c
        for _ in range(k):
            h = h * h
        return x.clamp(min=0) - h * a
    return f


def poly(d, T, cut=False, factored=False):
    """relu(x) + a (d1 + a (d2 + ...)), a = min(|x|, T); cut: nothing but relu beyond T; factored: times (T - a)"""
    def f(x):
        a = x.abs().clamp(max=T)
        h = torch.full_like(a, d[-1])
        for c in d[-2::-1]:
            h = h * a + c
        b = h * a
        if factored:
            b = b * (T - a)
        if cut:
            b = torch.where(x.abs() >= T, torch.zeros_like(b), b)
        return b + x.clamp(min=0)
    return f


VAR = {"tanh form": lambda x: torch.nn.functional.gelu(x, approximate="tanh"),
       "first fit (T 3.75)": poly(OLD, 3.75),
       }
extra = [a for a in sys.argv[2:]]
for spec in extra:                                   # name:T:0:d1,d2,... (plain polynomial) or name:T:k:q0,q1,... (k > 0)
    name, T, k, ds = spec.split(":")
    cs = [float(v) for v in ds.split(",")]
    VAR[name] = powform(cs, float(T), int(k)) if int(k) > 0 else poly(cs, float(T))


class Act(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


feats = []
for lang in ("ja", "en"):
    for m in json.load(open(f"/work/fleurs_{lang}/meta.json"))[:n]:
        audio, _ = sf.read(f"/work/fleurs_{lang}/{m['file']}", dtype="float32")
        feats.append(proc(audio, sampling_rate=16000, return_tensors="pt").input_features)
with torch.no_grad():
    ref = [enc(f).last_hidden_state[0].double() for f in feats]
    for name, fn in VAR.items():
        for L in enc.layers:
            L.activation_fn = Act(fn)
        out = [enc(f).last_hidden_state[0].double() for f in feats]
        err = [float((o - r).norm() / r.norm()) for o, r in zip(out, ref)]
        pcc = [float(torch.stack([torch.corrcoef(torch.stack([o[i], r[i]]))[0, 1] for i in range(0, o.shape[0], 10)]).mean()) for o, r in zip(out, ref)]
        print(f"GM {name:28s} encoder output err {100 * np.mean(err):6.3f}% (per clip {' '.join(f'{100 * e:.3f}' for e in err)})  frame pcc {np.mean(pcc):.6f}", flush=True)
