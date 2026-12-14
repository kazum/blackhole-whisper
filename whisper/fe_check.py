"""FE_SHORT: the encoder's input and the 8 resident K/V views, FE_SHORT=0 against FE_SHORT=1, per clip.
  cd /tt && timeout 1500 python3 /work/fe_check.py off|on /tmp/x.pt [per_class]   (one process per mode;
  compare with fe_cmp.py). Every clip is encoded twice in a row (determinism of each mode by itself).
Clips from fleurs_ja + fleurs_en chosen by FastLogMel's frame count n: at / just past every bucket boundary, short,
long (full-length fallback) and spread. OFF: the single trace with the front end's output copied out (EncPipe.tap);
ON: the bucket's front-end trace + rebuild, then the encoder trace; F read back. (Both modes in one process do not
work: the second pipe's tensors are allocated after the first pipe's capture and get overwritten.) K/V views are
stored as per-frame checksums. Rows 0..1499 compared as raw
bfloat16 (rows 1500..1503 are tile padding: the stock front end leaves varying garbage there, see fe_probe2.py)."""
import json, os, sys
import soundfile as sf
import torch
import ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sram_whisper as SW
import enc_variants, fe_short
from enc_pipe import EncPipe
from feat_fast import FastLogMel
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

mode, dst = sys.argv[1], sys.argv[2]
k = int(sys.argv[3]) if len(sys.argv) > 3 else 2
os.environ["FE_SHORT"] = "1" if mode == "on" else "0"
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192 if mode == "on" else F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    enc_variants.install("fast12")
    w = SW.SramWhisper(dev, "ja", json.load(open("/work/vocab/keep_ja_100.json")), {}, lookahead=2)
    pipe = w.enc_pipe = EncPipe(w)
    if mode == "off":       # the front end's output copied out inside the trace (allocated before the capture)
        pipe.tap = ttnn.allocate_tensor_on_device(ttnn.TensorSpec([1, 1500, 1280], ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG), dev)
    ff = FastLogMel(w.proc.feature_extractor)
    w.feat_fast = ff
    cands = []
    for lang in ("ja", "en"):
        for m in json.load(open(f"/work/fleurs_{lang}/meta.json")):
            p = f"/work/fleurs_{lang}/{m['file']}"
            cands.append((ff.frames_needed(min(sf.info(p).frames, 480000)), p))
    bs = fe_short.buckets_from_env()
    pick, seen = [], set()
    def take(pred, cnt):
        for n, p in cands:
            if cnt and p not in seen and pred(n):
                pick.append((n, p)); seen.add(p); cnt -= 1
    for b in bs:
        take(lambda n, b=b: n == b, k)              # exactly at the bucket size
        take(lambda n, b=b: n == b + 64, k)         # just past it (next bucket)
    take(lambda n: n is not None and n <= 640, k)   # short
    take(lambda n: n is None or n > bs[-1], k + 1)  # full-length fallback
    take(lambda n: True, max(0, 24 - len(pick)))     # spread (meta order)
    auds = [sf.read(p, dtype="float32")[0] for _, p in pick]

    def fhash(v, j):
        """per-frame checksum of a view: kt [.., 64, 1536] (frames last), vt [.., 1536, 64]"""
        x = v.view(torch.int16).to(torch.int64)
        x = x.reshape(-1, x.shape[-1]) if j % 2 == 0 else x.reshape(-1, x.shape[-2], x.shape[-1]).permute(1, 0, 2).reshape(x.shape[-2], -1).T
        wts = torch.arange(1, x.shape[0] + 1, dtype=torch.int64).reshape(-1, 1) * 1000003
        return (x * wts).sum(0)
    views = lambda: [fhash(ttnn.to_torch(t), j) for j, t in enumerate(t for l in w.dec.layers for t in (l.kt, l.vt))]
    shapes = [tuple(t.shape) for l in w.dec.layers for t in (l.kt, l.vt)]
    tap = (lambda: ttnn.to_torch(pipe.tap)) if mode == "off" else (lambda: ttnn.to_torch(pipe.F))
    out = dict(mode=mode, shapes=shapes, clips=[])
    for i, ((n, p), a) in enumerate(zip(pick, auds)):
        rec = dict(n=n, p=p)
        for rep in range(2):                         # twice: is a mode deterministic by itself?
            w.encode(a); ttnn.synchronize_device(dev)
            rec[f"in{rep}"] = tap().reshape(-1, 1280).view(torch.int16).clone()
            rec[f"v{rep}"] = views()
        rec["m"] = pipe.next_m
        out["clips"].append(rec)
        print(f"CLIP {i} {p.split('/')[-2][-2:]}:{p.split('/')[-1]} n {n} m {pipe.next_m}", flush=True)
    torch.save(out, dst)
except Exception:
    import traceback
    traceback.print_exc()
ttnn.close_mesh_device(dev)
