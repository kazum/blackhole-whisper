"""Host only: distribution of the encoder fc1's pre-activations in the float model on real clips, and what a GELU
approximation costs under it.

  python3 /work/fc1_hist.py [n clips per language]
Saves the histogram (bins of 0.01 on [-64, 64], all layers and clips pooled, and per layer) to /work/cache/fc1_hist.pt.
"""
import json, math, sys
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
enc = hf.model.encoder
LO, HI, NB = -64.0, 64.0, 12800
hist = torch.zeros(len(enc.layers), NB, dtype=torch.float64)
pre = {}
hooks = [L.fc1.register_forward_hook(lambda mod, i, o, li=li: pre.__setitem__(li, o.detach())) for li, L in enumerate(enc.layers)]
with torch.no_grad():
    for lang in ("ja", "en"):
        for m in json.load(open(f"/work/fleurs_{lang}/meta.json"))[:n]:
            audio, _ = sf.read(f"/work/fleurs_{lang}/{m['file']}", dtype="float32")
            enc(proc(audio, sampling_rate=16000, return_tensors="pt").input_features)
            for li, x in pre.items():
                hist[li] += torch.histc(x.double().flatten().clamp(LO, HI - 1e-6), NB, LO, HI)
torch.save({"hist": hist, "lo": LO, "hi": HI}, "/work/cache/fc1_hist.pt")
c = torch.linspace(LO, HI, NB + 1, dtype=torch.float64)
c = (c[:-1] + c[1:]) / 2
tot = hist.sum(0)
frac = lambda mask: float(tot[mask].sum() / tot.sum())
print(f"STAT pooled: mean {float((tot * c).sum() / tot.sum()):.3f}, |x| > 3.75: {frac(c.abs() > 3.75):.4f} (x < -3.75: {frac(c < -3.75):.4f}, "
      f"x > 3.75: {frac(c > 3.75):.5f}), |x| > 8: {frac(c.abs() > 8):.5f}, x < -1: {frac(c < -1):.4f}, |x| < 1: {frac(c.abs() < 1):.4f}")
for li in (0, 4, 8, 12, 16, 20, 24, 28, 31):
    h = hist[li]
    f = lambda mask: float(h[mask].sum() / h.sum())
    mean = float((h * c).sum() / h.sum())
    std = float(((h * (c - mean) ** 2).sum() / h.sum()).sqrt())
    print(f"STAT layer {li:2d}: mean {mean:6.3f} std {std:5.3f}; x < -3.75: {f(c < -3.75):.4f}, x > 3.75: {f(c > 3.75):.5f}, |x| > 8: {f(c.abs() > 8):.5f}")
