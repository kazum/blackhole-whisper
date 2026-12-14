import time, json, numpy as np, soundfile as sf, torch, sys
sys.path.insert(0,"/work")
from transformers import WhisperProcessor
from feat_fast import FastLogMel, HOP, N_FFT, N_FRAMES
fe = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo").feature_extractor
f = FastLogMel(fe)
meta = json.load(open("/work/fleurs_ja/meta.json"))[:100]
auds = [sf.read("/work/fleurs_ja/"+m["file"], dtype="float32")[0] for m in meta]
T = {}
def tick(k, t0):
    t = time.perf_counter(); T.setdefault(k, []).append(t - t0); return t
for rep in range(2):
  T.clear()
  for a in auds:
    t = time.perf_counter()
    n = f.frames_needed(len(a)); ns = (n - 1) * HOP + N_FFT // 2 + 1
    w = np.zeros((1, ns), np.float32); m = min(len(a), ns); w[0, :m] = a[:m]; x = torch.from_numpy(w)
    xp = torch.nn.functional.pad(x.view(1, 1, -1), [200, 200], mode="reflect").view(1, -1)[:, :(n - 1) * HOP + N_FFT]; t = tick("pad", t)
    s = torch.stft(xp, 400, 160, window=f.win, center=False, return_complex=True); t = tick("stft", t)
    mag = (s.abs() ** 2).contiguous(); t = tick("abs2", t)
    mel = f.mf.T @ mag; t = tick("matmul", t)
    log = torch.clamp(mel, min=1e-10).log10(); t = tick("log", t)
    log = torch.maximum(log, log.max() - 8.0); log = (log + 4.0) / 4.0; t = tick("clamp/scale", t)
    out = torch.empty((1, 128, N_FRAMES)); out[:, :, :n] = log; out[:, :, n:] = log[:, :, n - 1:n]; t = tick("fill", t)
    t0 = time.perf_counter(); f(a); tick("total FastLogMel", t0)
print({k: round(np.median(v)*1e3, 3) for k, v in T.items()})
