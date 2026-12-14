import time, json, numpy as np, soundfile as sf, torch
from transformers import WhisperProcessor
fe = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo").feature_extractor
meta = json.load(open("/work/fleurs_ja/meta.json"))[:40]
auds = [sf.read("/work/fleurs_ja/"+m["file"], dtype="float32")[0] for m in meta]
win = torch.hann_window(400); mf = torch.from_numpy(fe.mel_filters).float()
T = {}
def tick(k, t0):
    t = time.perf_counter(); T.setdefault(k, []).append(t - t0); return t
for a in auds:
    t = time.perf_counter()
    w = np.zeros((1, 480000), np.float32); w[0, :len(a)] = a; t = tick("pad", t)
    x = torch.from_numpy(w); t = tick("from_numpy", t)
    s = torch.stft(x, 400, 160, window=win, return_complex=True); t = tick("stft", t)
    m = (s[..., :-1].abs() ** 2).contiguous(); t = tick("abs2", t)
    me = mf.T @ m; t = tick("matmul", t)
    l = torch.clamp(me, min=1e-10).log10(); t = tick("log", t)
    l = torch.maximum(l, l.max() - 8.0); l = (l + 4.0) / 4.0; t = tick("clamp/scale", t)
    o = torch.from_numpy(l.numpy()); t = tick("numpy", t)
for k, v in T.items(): print(f"{k:12s} {np.median(v)*1e3:.3f} ms")
