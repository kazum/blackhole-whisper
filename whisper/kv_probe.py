"""Device time of K/V-preparation variants (enc_pipe_kv.EncPipeKV) and bit-identity of their 8 staged tensors
against kv_mode "v2" on the same encoder output (clip f0000).
  cd /tt && timeout 600 python3 /work/kv_probe.py [--modes v2,f1,f2a] [--iters 30] [--profile f2a]
Each mode: one warm-up call, then captured alone in a trace, executed --iters times (blocking), median ms.
--profile M: every op of mode M timed alone (10x in a trace, as pipe_probe.py --profile)."""
import argparse, json, sys, time
import numpy as np
import soundfile as sf
import torch
import ttnn
sys.path.insert(0, "/work")
import sram_whisper as SW
import enc_pipe as EP
import enc_pipe_kv as EK
from feat_fast import FastLogMel
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--modes", default="v2,f1")
ap.add_argument("--profile", default="")
ap.add_argument("--enc", default="fast8")
ap.add_argument("--heads-dram", action="store_true")
ap.add_argument("--prog", default="", help="in0_block_w,out_subblock_h,out_subblock_w,per_core_M,per_core_N,gx,gy[;...]: "
                "each config runs every mode in --prog-modes")
ap.add_argument("--prog-modes", default="f2e")
a = ap.parse_args()

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE,
                            trace_region_size=F.WHISPER_TRACE_REGION_SIZE)


def timed(fn, n):
    out = fn()
    for y, _ in out:
        ttnn.deallocate(y)
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    out = fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3, out, tid


def bits(x):
    return x.float().contiguous().view(torch.int32)


try:
    import enc_variants
    enc_variants.install(a.enc)
    w = SW.SramWhisper(dev, "ja", json.load(open("/work/vocab/keep_ja_100.json")), {}, lookahead=2)
    fast = FastLogMel(w.proc.feature_extractor)
    audio = sf.read("/work/fleurs_ja/f0000.wav", dtype="float32")[0]
    w.dec.arena.release()
    pipe = EK.EncPipeKV(w, host="row", heads_l1=not a.heads_dram)
    def mkprog(txt):
        ib, sh, sw, pm, pn, gx, gy = map(int, txt.split(","))
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(gx, gy), in0_block_w=ib, out_subblock_h=sh, out_subblock_w=sw,
            per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None)
    print("grid", dev.compute_with_storage_grid_size(), flush=True)
    host = pipe.host_features(fast(audio))
    pipe.tin = ttnn.allocate_tensor_on_device(host.spec, dev)
    ttnn.copy_host_to_device_tensor(host, pipe.tin)
    emb = pipe.front_end(pipe.tin)
    enc = F.encoder(w.cfg, inputs_embeds=emb, parameters=w.params.encoder)
    ttnn.synchronize_device(dev)
    print("enc", enc.shape, enc.dtype, enc.memory_config().buffer_type,
          "kt", w.dec.layers[0].kt.shape, w.dec.layers[0].kt.dtype, "vt", w.dec.layers[0].vt.shape, flush=True)
    try:
        from sram_decoder import S_PAD
        pipe._wcache = {}
        wkv, bkv = pipe._w2(0)
        for nm, x in (("1500", ttnn.to_memory_config(enc, EP.L1)), ("1536", ttnn.pad(enc, [(0, 36), (0, 0)], 0.0, memory_config=EP.L1))):
            prm = ttnn.create_matmul_attributes(x, wkv, ttnn.MatmulParams(), [None])
            c = prm.compute_kernel_config
            print(f"CFG {nm}: ckc " + " ".join(f"{k}={getattr(c, k, '?')}" for k in ("math_fidelity", "fp32_dest_acc_en", "packer_l1_acc", "math_approx_mode")), flush=True)
            ttnn.deallocate(x)
    except Exception as e:
        print("CFG failed", str(e).splitlines()[0][:300], flush=True)
    ref = None
    modes = [(m, None) for m in a.modes.split(",")]
    if "v2" not in a.modes.split(","):
        modes = [("v2", None)] + modes
    for pr in (a.prog.split(";") if a.prog else []):
        modes += [(m, pr) for m in a.prog_modes.split(",")]
    for mode, pr in modes:
        pipe.kv_mode = mode
        pipe.prog = mkprog(pr) if pr else None
        if pr:
            mode = f"{mode}[{pr}]"
        try:
            ms, st, tid = timed(lambda: pipe.kv(enc), a.iters)
        except Exception as e:
            print(f"KV {mode}: FAILED {type(e).__name__}: {str(e).splitlines()[0][:300]}", flush=True)
            continue
        got = [ttnn.to_torch(y) for y, _ in st]
        info = [(tuple(y.shape), str(y.dtype).split('.')[-1]) for y, _ in st]
        if ref is None:
            ref, rinfo = got, info
            print(f"KV {mode}: {ms:.3f} ms  (reference) outputs {info[:2]}", flush=True)
        else:
            shp = info == rinfo
            same = shp and all(torch.equal(x.float(), y.float()) for x, y in zip(ref, got))
            bit = shp and all(torch.equal(bits(x), bits(y)) for x, y in zip(ref, got))
            md = max(float((x.float() - y.float()).abs().max()) for x, y in zip(ref, got)) if shp else float("nan")
            print(f"KV {mode}: {ms:.3f} ms  shapes_ok {shp}  equal {same}  bitwise {bit}  max diff {md:.3g}"
                  + ("" if shp else f"  got {info[:2]}"), flush=True)
            if shp and not bit:
                for j, (x, y) in enumerate(zip(ref, got)):
                    d = (x.float() - y.float()).abs()
                    dv = d[..., :1500] if j % 2 == 0 else d[..., :1500, :]
                    dp = d[..., 1500:] if j % 2 == 0 else d[..., 1500:, :]
                    print(f"   out{j} {'K' if j % 2 == 0 else 'V'}: max {float(d.max()):.3g}  valid {float(dv.max()):.3g} "
                          f"(n {int((dv > 0).sum())})  pad {float(dp.max()):.3g}  bitdiff {int((bits(x) != bits(y)).sum())}",
                          flush=True)
        ttnn.release_trace(dev, tid)
        for y, _ in st:
            ttnn.deallocate(y)
    if a.profile:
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
        for pm in a.profile.split(","):
            pipe.kv_mode = pm
            rows.clear()
            EP.HOOK = hook
            pipe.prog = None
            try:
                st = pipe.kv(enc)
            except Exception as e:
                print(f"PROF {pm}: FAILED after {[n_ for n_, _ in rows][-2:]}: {str(e).splitlines()[0][:200]}", flush=True)
                st = []
            EP.HOOK = None
            for y, _ in st:
                ttnn.deallocate(y)
            seen = {}
            for n_, m in rows:
                seen.setdefault(n_, []).append(m)
            print(f"PROF {pm}: {len(rows)} ops, sum {sum(m for _, m in rows)*1e3:.0f} us", flush=True)
            for n_, ms_ in seen.items():
                print(f"PROF   {n_:20s} x{len(ms_)}  {np.median(ms_)*1e3:7.1f} us", flush=True)
except Exception:
    import traceback
    traceback.print_exc()
ttnn.close_mesh_device(dev)
