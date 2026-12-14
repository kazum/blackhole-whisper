"""Bit-identity of the resident cross-attention keys/values (layer.kt / layer.vt of the 4 decoder layers) between
encode() variants, plus per-stage timing.
  cd /tt && python3 /work/enc_pipe_check.py [--n 20] [--clips /work/fleurs_ja] [--pipe k=v ...] [--features hf|fast]
           [--time N]
For each clip: reference = the eager path (HF features, enc_mode eager), then the variant (EncPipe with --pipe knobs,
--features); the 8 views are read back after each and compared exactly. --time N: afterwards N clips per mode,
alternating, per-stage medians (encode() only, no decoding)."""
import argparse, json, os, sys, time
import numpy as np
import soundfile as sf
import torch
import ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # (modules next to this file)
import sram_whisper as SW
from enc_pipe import EncPipe
from feat_fast import FastLogMel
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--clips", default="/work/fleurs_ja")
ap.add_argument("--lang", default="ja")
ap.add_argument("--keep", default="/work/vocab/keep_ja_100.json")
ap.add_argument("--enc", default="fast8")
ap.add_argument("--pipe", action="append", default=[])
ap.add_argument("--features", default="fast")
ap.add_argument("--time", type=int, default=0)
a = ap.parse_args()

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE,
                            trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    import enc_variants
    enc_variants.install(a.enc)
    w = SW.SramWhisper(dev, a.lang, json.load(open(a.keep)), {}, lookahead=2)
    pipe = EncPipe(w, **{k: (int(v) if v.isdigit() else v) for k, v in (o.split("=") for o in a.pipe)})
    fast = FastLogMel(w.proc.feature_extractor)
    meta = json.load(open(os.path.join(a.clips, "meta.json")))
    auds = [sf.read(os.path.join(a.clips, m["file"]), dtype="float32")[0] for m in meta[:max(a.n, a.time)]]

    def mode(new):
        w.enc_pipe = pipe if new else None
        w.feat_fast = fast if (new and a.features == "fast") else None

    def views():
        ttnn.synchronize_device(dev)
        return [ttnn.to_torch(t).float() for l in w.dec.layers for t in (l.kt, l.vt)]
    for new in (False, True, False, True):           # warm-up both (captures)
        print("WARM", new, flush=True); mode(new); w.encode(auds[0])
    print("WARM done", flush=True)
    bad = 0
    for i in range(a.n):
        mode(False); w.encode(auds[i]); r = views()
        mode(True); w.encode(auds[i]); g = views()
        d = [float((x - y).abs().max()) for x, y in zip(r, g)]
        eq = all(torch.equal(x, y) for x, y in zip(r, g))
        bad += not eq
        if not eq or i < 2:
            print(f"CLIP {meta[i]['file']}: identical {eq}, max abs diff per view {['%.3g' % x for x in d]}", flush=True)
    print(f"CHECK {a.n} clips, {a.n - bad} identical, knobs {a.pipe} features {a.features}", flush=True)
    if a.time:
        rows = {False: [], True: []}
        for i in range(a.time):
            for new in (False, True):
                mode(new); rows[new].append(w.encode(auds[i]))
        for new in (False, True):
            rs = rows[new]
            print(("TIME new " if new else "TIME old ") + "  ".join(f"{k} {np.median([r[k] for r in rs]):.3f}" for k in rs[0]) +
                  f"  total {np.median([sum(r.values()) for r in rs]):.3f} ms (median of {len(rs)})", flush=True)
except Exception:
    import traceback
    traceback.print_exc()
ttnn.close_mesh_device(dev)
