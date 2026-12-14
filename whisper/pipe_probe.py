"""Device time of the parts of EncPipe's trace, and of K/V-preparation variants (bit-identity against kv v1).
  cd /tt && timeout 600 python3 /work/pipe_probe.py [--iters 30] [--kv v1,...] [--profile]
Each part is captured alone in a trace and executed --iters times (blocking); median ms. Inputs: features of clip
f0000 (front end), the front end's output (encoder), the encoder's output (K/V). --profile: every op of the K/V
sequence of one layer captured 10x in a trace (as enc_speed.py --profile)."""
import argparse, json, os, sys, time
import numpy as np
import soundfile as sf
import torch
import ttnn
sys.path.insert(0, "/work")
import sram_whisper as SW
import enc_pipe as EP
from feat_fast import FastLogMel
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--kv", default="v1")
ap.add_argument("--profile", action="store_true")
ap.add_argument("--enc", default="fast8")
ap.add_argument("--parts", default="front,encoder,kv,all")
a = ap.parse_args()

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE,
                            trace_region_size=F.WHISPER_TRACE_REGION_SIZE)


def timed(fn, n):
    """fn once (warm-up), then captured; returns (median ms, outputs of the capture, trace id)"""
    out = fn()
    ttnn.synchronize_device(dev)
    for t in (out if isinstance(out, (list, tuple)) else [out]):
        for x in (t if isinstance(t, tuple) else [t]):
            if isinstance(x, ttnn.Tensor) and x.is_allocated() and x.storage_type() == ttnn.StorageType.DEVICE:
                pass
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    out = fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3, out, tid


try:
    import enc_variants
    enc_variants.install(a.enc)
    w = SW.SramWhisper(dev, "ja", json.load(open("/work/vocab/keep_ja_100.json")), {}, lookahead=2)
    fast = FastLogMel(w.proc.feature_extractor)
    audio = sf.read("/work/fleurs_ja/f0000.wav", dtype="float32")[0]
    w.dec.arena.release()                        # the SRAM is the encoder's for the whole probe
    pipe = EP.EncPipe(w, host="row")
    host = pipe.host_features(fast(audio))
    pipe.tin = ttnn.allocate_tensor_on_device(host.spec, dev)
    ttnn.copy_host_to_device_tensor(host, pipe.tin)
    parts = a.parts.split(",")
    emb = pipe.front_end(pipe.tin)
    enc = F.encoder(w.cfg, inputs_embeds=emb, parameters=w.params.encoder)
    ttnn.synchronize_device(dev)
    res = {}
    if "front" in parts:
        ms, o, tid = timed(lambda: pipe.front_end(pipe.tin), a.iters)
        print(f"PART front end (to_layout + transpose + 5 conv1d + 2 gelu + concat): {ms:.3f} ms", flush=True)
        ttnn.release_trace(dev, tid); ttnn.deallocate(o)
    if "encoder" in parts:
        ms, o, tid = timed(lambda: F.encoder(w.cfg, inputs_embeds=emb, parameters=w.params.encoder), a.iters)
        print(f"PART encoder ({a.enc}): {ms:.3f} ms", flush=True)
        ttnn.release_trace(dev, tid); ttnn.deallocate(o)
    ref = None
    for mode in a.kv.split(","):
        if "kv" not in parts:
            break
        pipe.kv_mode = mode
        ms, st, tid = timed(lambda: pipe.kv(enc), a.iters)
        got = [ttnn.to_torch(y).float() for y, _ in st]
        if ref is None:
            ref = got
        same = all(torch.equal(x, y) for x, y in zip(ref, got))
        print(f"PART K/V {mode}: {ms:.3f} ms  identical to {a.kv.split(',')[0]}: {same}  "
              f"max diff {max(float((x - y).abs().max()) for x, y in zip(ref, got)):.3g}", flush=True)
        ttnn.release_trace(dev, tid)
        for y, _ in st:
            ttnn.deallocate(y)
    pipe.kv_mode = "v1"
    if "all" in parts:
        ms, st, tid = timed(pipe.body, a.iters)
        print(f"PART whole trace (front end + encoder + K/V v1): {ms:.3f} ms", flush=True)
        ttnn.release_trace(dev, tid)
        for y, _ in st:
            ttnn.deallocate(y)
    if a.profile:
        EP.HOOK_PROFILE = True
        rows = []

        def hook(name, fn):
            out = fn(); ttnn.synchronize_device(dev)

            def body():
                for _ in range(10):
                    o = fn()
                    for t in (o if isinstance(o, (list, tuple)) else [o]):
                        ttnn.deallocate(t)
            tid = ttnn.begin_trace_capture(dev, cq_id=0); body(); ttnn.end_trace_capture(dev, tid, cq_id=0)
            ts = []
            for _ in range(7):
                t0 = time.perf_counter(); ttnn.execute_trace(dev, tid, cq_id=0, blocking=True); ts.append(time.perf_counter() - t0)
            ttnn.release_trace(dev, tid)
            rows.append((name, float(np.median(ts)) * 1e3 / 10))
            return out
        EP.HOOK = hook
        st = pipe.kv(enc)
        EP.HOOK = None
        for y, _ in st:
            ttnn.deallocate(y)
        tot = sum(m for _, m in rows)
        print(f"PROF K/V ops ({len(rows)}), sum {tot*1e3:.0f} us", flush=True)
        for n_, m in rows:
            print(f"PROF   {n_:28s} {m*1e3:7.1f} us", flush=True)
except Exception:
    import traceback
    traceback.print_exc()
ttnn.close_mesh_device(dev)
