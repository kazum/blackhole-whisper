"""Cross-attention K/V stage: device time of kv_mode v4 / v5 and their op costs, bit-identity of the 8 staged results.
  cd /tt && timeout 900 python3 /work/kv5_probe.py [--iters 40] [--rounds 3] [--profile] [--inplace] [--clips 3]
Setup as the pipeline (FE_SHORT=1, l1_small 8192, encoder fast12): one ordinary w.encode() per clip, then with the
SRAM released the encoder runs eagerly on the pipe's input F and the K/V stage of each mode is captured as its own
trace and executed --iters times per round (blocking; modes alternate within a round): median ms per mode.
--profile: every op of the stage alone (10x in a trace, as pipe_probe.py --profile), for v4 and v5.
--inplace: v4's (and v5's) trace again with ONE op run twice in place (its extra result dropped): the delta to the plain
trace = the op's cost inside the stage.
Identity: the 8 staged tensors of v5 against v4 as raw bytes (host buffer of the bfloat8_b tensors) for every clip."""
import argparse, json, os, sys, time
os.environ.setdefault("FE_SHORT", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import soundfile as sf
import torch
import ttnn
import sram_whisper as SW
import enc_pipe as EP
from feat_fast import FastLogMel
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=40)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--modes", default="v4,v5")
ap.add_argument("--profile", action="store_true")
ap.add_argument("--inplace", action="store_true")
ap.add_argument("--clips", type=int, default=2)
ap.add_argument("--lang", default="ja")
a = ap.parse_args()

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)


def raw(t):
    """bytes of a device tensor as stored (bfloat8_b: exponents + mantissas)"""
    h = t.cpu()
    try:
        hb = h.host_buffer()
        if not getattr(raw, "said", False):
            print("INFO host_buffer", type(hb), [x for x in dir(hb) if not x.startswith("__")][:20], flush=True)
            raw.said = True
        try:
            sh = hb.get_shard(ttnn.MeshCoordinate(0, 0))
            if not getattr(raw, "said2", False):
                print("INFO shard", type(sh), [x for x in dir(sh) if not x.startswith("__")][:20], flush=True)
                raw.said2 = True
            b = np.asarray(sh)
            if b.dtype != object and b.size:
                return torch.from_numpy(b.copy().view(np.uint8)).flatten()
        except Exception as e2:
            if not getattr(raw, "said3", False):
                print("INFO shard failed", str(e2)[:200], flush=True)
                raw.said3 = True
        for how in (lambda: np.frombuffer(memoryview(hb), dtype=np.uint8), lambda: np.frombuffer(bytes(hb), dtype=np.uint8),
                    lambda: np.asarray(hb, dtype=np.uint32), lambda: np.array(list(hb), dtype=np.uint32)):
            try:
                b = how()
                if b.size:
                    return torch.from_numpy(b.copy().view(np.uint8)).flatten()
            except Exception:
                pass
        raise RuntimeError("no way to read the host buffer")
    except Exception as e:
        if not getattr(raw, "warned", False):
            print("WARN raw bytes unavailable (%s): comparing the float32 bits of to_torch" % str(e)[:120], flush=True)
            raw.warned = True
        return ttnn.to_torch(t).float().contiguous().view(torch.int32).flatten()


def run_kv(pipe, mode, enc):
    pipe.kv_mode = mode
    return pipe.kv(enc)


def capture(fn):
    out = fn()
    for y, _ in out:
        ttnn.deallocate(y)
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    out = fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    return tid, out


def exe(tid):
    t0 = time.perf_counter()
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    return time.perf_counter() - t0


try:
    import enc_variants
    enc_variants.install("fast12")
    w = SW.SramWhisper(dev, a.lang, json.load(open(f"/work/vocab/keep_{a.lang}_100.json")), {}, lookahead=2)
    w.drain = False
    fast = FastLogMel(w.proc.feature_extractor)
    w.feat_fast = fast
    pipe = w.enc_pipe = EP.EncPipe(w, kv_mode="v4")
    meta = json.load(open(f"/work/fleurs_{a.lang}/meta.json"))
    modes = a.modes.split(",")
    for ci in range(a.clips):
        audio = sf.read(f"/work/fleurs_{a.lang}/{meta[ci]['file']}", dtype="float32")[0]
        w.encode(audio)
        ttnn.synchronize_device(dev)
        w.dec.arena.release()
        enc = F.encoder(w.cfg, inputs_embeds=pipe.F, parameters=w.params.encoder)
        ttnn.synchronize_device(dev)
        outs = {}
        for m in modes:
            st = run_kv(pipe, m, enc)
            ttnn.synchronize_device(dev)
            outs[m] = [raw(y) for y, _ in st]
            shapes = [tuple(y.shape) for y, _ in st]
            for y, _ in st:
                ttnn.deallocate(y)
        if ci == 0 and os.environ.get("KV5_SAVE"):
            sv = {}
            for m in modes:
                st = run_kv(pipe, m, enc); ttnn.synchronize_device(dev)
                sv[m] = [ttnn.to_torch(y).float() for y, _ in st[:2]]
                for y, _ in st:
                    ttnn.deallocate(y)
            torch.save(sv, os.environ["KV5_SAVE"])
        ref = outs[modes[0]]
        for m in modes[1:]:
            same = [bool(torch.equal(x, y)) for x, y in zip(ref, outs[m])]
            ndiff = [int((x != y).sum()) for x, y in zip(ref, outs[m])]
            fx = [x.view(torch.float32) if x.dtype == torch.int32 else None for x in ref]
            fy = [x.view(torch.float32) if x.dtype == torch.int32 else None for x in outs[m]]
            if fx[0] is not None and not all(same):
                d = [(x - y).abs() for x, y in zip(fx, fy)]
                rel = [float(((x - y).abs() / x.abs().clamp_min(1e-30))[x != y].max()) if bool((x != y).any()) else 0 for x, y in zip(fx, fy)]
                j = int((fx[0] != fy[0]).nonzero()[0])
                print(f"IDENT   max abs diff {[round(float(t.max()), 5) for t in d]} max rel {[round(r, 4) for r in rel]}; "
                      f"first differing value of view 0: v4 {float(fx[0][j])!r} v5 {float(fy[0][j])!r}", flush=True)
            print(f"IDENT clip {meta[ci]['file']} {m} vs {modes[0]}: {'IDENTICAL' if all(same) else 'DIFFER'} "
                  f"(bytes {[len(x) for x in ref][:2]}, differing {ndiff}) shapes {shapes[:2]}", flush=True)
        if ci == 0:
            tids = {}
            for m in modes:
                tids[m] = capture(lambda: run_kv(pipe, m, enc))
            ts = {m: [] for m in modes}
            for r in range(a.rounds):
                for m in modes:
                    for _ in range(a.iters):
                        ts[m].append(exe(tids[m][0]))
                print("TIME round %d: %s" % (r, "  ".join(f"{m} {np.median(ts[m][-a.iters:])*1e3:.4f} ms" for m in modes)), flush=True)
            print("TIME K/V stage (4 layers), medians: " + "  ".join(f"{m} {np.median(ts[m])*1e3:.4f} ms" for m in modes), flush=True)
            for m in modes:
                ttnn.release_trace(dev, tids[m][0])
                for y, _ in tids[m][1]:
                    ttnn.deallocate(y)
            if a.profile:
                for m in modes:
                    rows = []

                    def hook(name, fn):
                        out = fn(); ttnn.synchronize_device(dev)

                        def body():
                            for _ in range(10):
                                o = fn()
                                for t in (o if isinstance(o, (list, tuple)) else [o]):
                                    ttnn.deallocate(t)
                        tid = ttnn.begin_trace_capture(dev, cq_id=0); body(); ttnn.end_trace_capture(dev, tid, cq_id=0)
                        tt = []
                        for _ in range(9):
                            tt.append(exe(tid))
                        ttnn.release_trace(dev, tid)
                        rows.append((name, float(np.median(tt)) * 1e3 / 10))
                        return out
                    EP.HOOK = hook
                    st = run_kv(pipe, m, enc)
                    EP.HOOK = None
                    for y, _ in st:
                        ttnn.deallocate(y)
                    print(f"PROF {m}: ops alone, sum {sum(x for _, x in rows)*1e3:.0f} us", flush=True)
                    for n_, x in rows:
                        print(f"PROF {m}   {n_:12s} {x*1e3:7.1f} us", flush=True)
            if a.inplace:
                names = {"v4": ["enc_pad", "kv_linear", "kv_heads", "k_typecast", "v_clear", "v_typecast"],
                         "v5t": ["kv5", "k_typecast", "v_typecast"],
                         "v5": ["enc_pad", "kv_linear", "kv5"]}
                for m in modes:
                    res = {}
                    for target in [None] + names.get(m, []):
                        def hook(name, fn, target=target):
                            if name == target:
                                o = fn()
                                for t in (o if isinstance(o, (list, tuple)) else [o]):
                                    if isinstance(t, ttnn.Tensor):
                                        ttnn.deallocate(t)
                            return fn()
                        EP.HOOK = hook
                        tid, st = capture(lambda: run_kv(pipe, m, enc))
                        EP.HOOK = None
                        tt = []
                        for _ in range(a.iters):
                            tt.append(exe(tid))
                        res[target] = float(np.median(tt)) * 1e3
                        ttnn.release_trace(dev, tid)
                        for y, _ in st:
                            ttnn.deallocate(y)
                    base = res[None]
                    print(f"INPLACE {m}: stage {base:.4f} ms; each op doubled in place, delta per stage (4 layers; enc_pad once):", flush=True)
                    for k_, v_ in res.items():
                        if k_ is not None:
                            print(f"INPLACE {m}   {k_:12s} +{(v_ - base)*1e3:7.1f} us", flush=True)
        ttnn.deallocate(enc)
        w.dec.arena.restore(w.lang)
        ttnn.synchronize_device(dev)
except Exception:
    import traceback
    traceback.print_exc()
ttnn.close_mesh_device(dev)
