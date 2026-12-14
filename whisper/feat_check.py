"""feat_fast.FastLogMel vs the HF WhisperProcessor on every clip of both evaluation sets (host only, no device).
  python3 /work/feat_check.py [--threads N] [--round-to 64] [--extra 8] [--limit N] [--sets ja,en]
Prints the clips whose features differ (max abs difference > 0) and the median times of both."""
import argparse, json, os, sys, time
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperProcessor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feat_fast import FastLogMel

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--round-to", type=int, default=64)
ap.add_argument("--extra", type=int, default=8)
ap.add_argument("--limit", type=int)
ap.add_argument("--sets", default="ja,en")
a = ap.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)
proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo")
fast = FastLogMel(proc.feature_extractor, round_to=a.round_to, extra=a.extra)
print(f"torch threads {torch.get_num_threads()}, round_to {a.round_to}, extra {a.extra}", flush=True)
for lang in a.sets.split(","):
    d = f"/work/fleurs_{lang}"
    meta = json.load(open(os.path.join(d, "meta.json")))[:a.limit]
    bad, th, tf, frac = [], [], [], []
    for m in meta:
        audio, sr = sf.read(os.path.join(d, m["file"]), dtype="float32")
        assert sr == 16000
        t0 = time.perf_counter()
        ref = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
        t1 = time.perf_counter()
        got = fast(audio)
        t2 = time.perf_counter()
        th.append(t1 - t0); tf.append(t2 - t1)
        n = fast.frames_needed(len(audio))
        frac.append((n or 3000) / 3000)
        assert got.shape == ref.shape and got.dtype == ref.dtype
        diff = float((got - ref).abs().max())
        if diff != 0 or not torch.equal(got, ref):
            bad.append((m["file"], diff, len(audio)))
    print(f"{lang}: {len(meta)} clips, differing {len(bad)} {bad[:10]} | HF {np.median(th)*1e3:.3f} ms, fast {np.median(tf)*1e3:.3f} ms "
          f"(median), computed frames median {np.median(frac)*100:.0f}%, full fallbacks {fast.full}", flush=True)
