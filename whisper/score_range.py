"""Host only: the range of the encoder self-attention's scores (float model), for the fixed offset of our attention
program (enc_sdpa.SdpaK: p = exp(score - C) with tt-metal's approximate exp, C = 48).

  python3 /work/score_range.py [--n 30] [--langs ja,en] [--c 48]

What the program needs of a query's row of scores s (one head, 1500 keys):
  max s < C + 0.72      above it the exp saturates (the weights of the row's top keys come out too small)
  max s > C - 88 + m    below C - 88 the exp returns 0 (after the packer's ReLU): the keys within m of the row's
                        maximum must stay above that, m = 20 keeps every weight > 2e-9 of the largest
Reported per layer over all clips, heads and queries: the largest score, the smallest row maximum, and the margins to
the two limits. Clips: FLEURS test clips, and synthetic inputs a recogniser meets (silence, noise at three levels,
a tone, a click train, a clip scaled by 30 into clipping, a clip at 1% of its level).
"""
import argparse, json, os
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--langs", default="ja,en")
ap.add_argument("--c", type=float, default=48.0)
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
REPO = "openai/whisper-large-v3-turbo"
torch.set_num_threads(a.threads)
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
enc = hf.model.encoder
NL, H = len(enc.layers), hf.config.encoder_attention_heads
feats = lambda audio: proc(np.asarray(audio, dtype=np.float32), sampling_rate=16000, return_tensors="pt").input_features

inputs = []
first = None
for lang in a.langs.split(","):
    meta = json.load(open(f"/work/fleurs_{lang}/meta.json"))[:a.n]
    for m in meta:
        audio, _ = sf.read(f"/work/fleurs_{lang}/{m['file']}", dtype="float32")
        if first is None:
            first = audio
        inputs.append((f"{lang}:{m['file']}", "speech", audio))
rng = np.random.default_rng(0)
t = np.arange(16000 * 12) / 16000.0
inputs += [("silence", "synthetic", np.zeros(16000 * 10, dtype=np.float32)),
           ("noise 0.001", "synthetic", 0.001 * rng.standard_normal(16000 * 12)),
           ("noise 0.05", "synthetic", 0.05 * rng.standard_normal(16000 * 12)),
           ("noise 0.5", "synthetic", np.clip(0.5 * rng.standard_normal(16000 * 12), -1, 1)),
           ("tone 440 Hz", "synthetic", 0.3 * np.sin(2 * np.pi * 440 * t)),
           ("sweep", "synthetic", 0.3 * np.sin(2 * np.pi * (100 + 300 * t) * t)),
           ("clicks", "synthetic", (np.arange(16000 * 12) % 4000 == 0).astype(np.float32)),
           ("speech x30, clipped", "synthetic", np.clip(first * 30, -1, 1)),
           ("speech x0.01", "synthetic", first * 0.01),
           ("speech + noise 0.1", "synthetic", first + 0.1 * rng.standard_normal(len(first))),
           ("30 s of speech (looped)", "synthetic", np.tile(first, 1 + 480000 // len(first))[:480000])]

cur = {}


def hook(i):
    def f(mod, inp, out):
        at = enc.layers[i].self_attn
        x = out[0] if out.dim() == 3 else out                       # [1500, 1280]
        d = x.shape[-1] // H
        q = (at.q_proj(x) * d ** -0.5).reshape(-1, H, d).transpose(0, 1)
        k = at.k_proj(x).reshape(-1, H, d).transpose(0, 1)
        s = q @ k.transpose(1, 2)                                   # [H, 1500, 1500]
        rm = s.max(-1).values
        cur[i] = (float(s.max()), float(rm.min()), float(s.min()), float(torch.quantile(rm.flatten()[::7], 0.001)))
    return f


for i, l in enumerate(enc.layers):
    l.self_attn_layer_norm.register_forward_hook(hook(i))

G = {}                                                              # kind -> [layer] -> (max, min row max, min, q0.1%)
worst = {}
with torch.no_grad():
    for name, kind, audio in inputs:
        cur.clear()
        enc(feats(audio))
        g = G.setdefault(kind, [[-1e9, 1e9, 1e9, 1e9] for _ in range(NL)])
        for i in range(NL):
            mx, rmin, mn, q = cur[i]
            g[i] = [max(g[i][0], mx), min(g[i][1], rmin), min(g[i][2], mn), min(g[i][3], q)]
        mx = max(v[0] for v in cur.values()); rmin = min(v[1] for v in cur.values())
        worst[name] = (mx, rmin)
        if kind == "synthetic":
            print(f"SR   {name:26s} largest score {mx:7.2f}  smallest row maximum {rmin:7.2f}", flush=True)
for kind, g in G.items():
    n = sum(1 for x in inputs if x[1] == kind)
    print(f"SR {kind} ({n} inputs): per layer [largest score | smallest row maximum | 0.1% quantile of the row maxima | smallest score]")
    for i in range(NL):
        print(f"SR   L{i:<2d} {g[i][0]:7.2f} | {g[i][1]:7.2f} | {g[i][3]:7.2f} | {g[i][2]:8.2f}")
    mx = max(v[0] for v in g); rmin = min(v[1] for v in g)
    print(f"SR   all layers: largest score {mx:.2f} (limit {a.c + 0.72:.2f}: margin {a.c + 0.72 - mx:.2f}); smallest row maximum {rmin:.2f} "
          f"(the exp is 0 below {a.c - 88:.2f}: {rmin - (a.c - 88):.2f} of range below the row's maximum)", flush=True)
allmx = max(v[0] for v in worst.values()); allrm = min(v[1] for v in worst.values())
print(f"SR over everything: scores up to {allmx:.2f}, row maxima down to {allrm:.2f}; any C in ({allmx - 0.72:.2f}, {allrm + 88 - 20:.2f}) "
      f"keeps the top unsaturated and 20 below every row's maximum representable; C = {a.c}", flush=True)
