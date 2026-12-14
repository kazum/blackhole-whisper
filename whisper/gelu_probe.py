"""Probe for cheap SFPU GELU routines (copy of fc1_probe.py, extended): speed inside the fc1 and the routine's own error.

  cd /tt && python3 /work/gelu_probe.py [variant ...] [fid=lofi] [notime] [noerr] [out8]
Phase 1 (time): one core's share of the encoder fc1 as in fc1_probe.py (in0 5 x 40 tiles bfloat16, in1 40 x 16
tiles 8-bit, + bias; 80 output tiles), 4 cores, operands resident in L1, kernels/fc1g_compute.cpp runs the fc1 REP
times per launch; time per fc1 = (launch with 9 - launch with 1) / 8.
Phase 2 (err): DEST is loaded with chosen x values through the same matmul kernel at HiFi4: x = hi + mid + lo (three
bfloat16 parts, in0 tiles) times identity tiles (in1), so DEST holds x to ~fp32; the routine runs on it and the result
is packed as float32. The x actually in DEST is read back with the 'none' variant. Errors vs the exact GELU
x * Phi(x) are reported on a dense grid over [-8, 8] and on N(0, 1) samples (max abs, mean, rms).
"""
import os, sys, time
import numpy as np
import torch
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S

BF16, BFP8, F32, TILE = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32, ttnn.TILE_LAYOUT
OPT = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
FIDS = {"hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3, "hifi4": ttnn.MathFidelity.HiFi4, "lofi": ttnn.MathFidelity.LoFi}
FID = FIDS[OPT.get("fid", "lofi")]
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600, trace_region_size=64 << 20)
rel = lambda a, b: float((a - b).norm() / b.norm())


def trace_us(fn, reps=(10, 30), iters=15):
    fn(); ttnn.synchronize_device(dev)
    out = []
    for r in reps:
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(r):
            fn()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.synchronize_device(dev)
        ts = []
        for _ in range(iters):
            t = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append(time.perf_counter() - t)
        ttnn.release_trace(dev, tid)
        out.append(float(np.median(ts)))
    return (out[1] - out[0]) / (reps[1] - reps[0]) * 1e6


# name: (fp32 accumulation, RT, CT, gelu mode, FG_FN, flags)
VARIANTS = {
    "fp32_1x4_none": (True, 1, 4, 0, 0, ()),
    "fp32_1x4_pack_fast": (True, 1, 4, 1, 1, ()),
    "fp32_1x4_pack_appx": (True, 1, 4, 1, 2, ()),
    "fp32_1x4_pack_r6": (True, 1, 4, 1, 3, ()),
    "fp32_1x4_pack_r7": (True, 1, 4, 1, 4, ()),
    "fp32_1x4_pack_lean": (True, 1, 4, 1, 5, ()),
    "fp32_1x4_pack_copy": (True, 1, 4, 1, 6, ()),
    "fp32_1x4_pack_empty": (True, 1, 4, 1, 7, ()),
    "fp32_1x4_pack_copymt": (True, 1, 4, 1, 8, ()),
    "fp32_1x4_pack_copy2": (True, 1, 4, 1, 9, ()),
    "fp32_1x4_pack_r6mt": (True, 1, 4, 1, 10, ()),
    "fp32_1x4_pack_r7mt": (True, 1, 4, 1, 11, ()),
    "fp32_1x4_pack_r6i": (True, 1, 4, 1, 12, ()),
    "fp32_1x4_pack_r7i": (True, 1, 4, 1, 13, ()),
    "fp32_1x4_pack_p8": (True, 1, 4, 1, 14, ()),
}
for _v in list(VARIANTS):                      # timing-only variants: the routine applied 2 / 4 times per tile
    if VARIANTS[_v][3] == 1:
        for _k in (2, 4):
            VARIANTS[f"{_v}_x{_k}"] = VARIANTS[_v][:5] + (VARIANTS[_v][5] + (f"FG_REP={_k}",),)
names = [a for a in sys.argv[1:] if a in VARIANTS] or list(VARIANTS)
exact_gelu = lambda t: torch.nn.functional.gelu(t.double())


def desc(r, v, rep, m, n, kt, fid, tens):
    fp32, rt, ct, gelu, fn, flags = VARIANTS[v]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=fp32, dst_full_sync_en=False)
    kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/fc1g_compute.cpp", core_ranges=r.cores, compile_time_args=[],
                                defines=[("FP_GELU", str(gelu)), ("FG_FN", str(fn))] + [tuple((f + "=1").split("=")[:2]) for f in flags],
                                named_compile_time_args=[("cb_in0", 0), ("cb_in1", 1), ("cb_out", 2), ("m", m), ("n", n),
                                                         ("kt", kt), ("rt", rt), ("ct", ct)],
                                runtime_args=[(c, [rep]) for c in r.core_list], config=cfg)]
    tcb = ttnn.cb_descriptor_from_sharded_tensor
    return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[tcb(i, t) for i, t in enumerate(tens)])


def errmsg(v, e):
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {v}: {type(e).__name__}: {' | '.join(lines[i:i+6])[:1400]}", flush=True)


try:
    torch.manual_seed(0)
    r = S.Ring(dev, 2, 2, 0, 0)
    H = r.n
    put = lambda host, dtype, mem: ttnn.from_torch(host, dtype=dtype, layout=TILE, device=dev, memory_config=mem)

    # ---------------- phase 1: time inside the fc1 ----------------
    if "notime" not in sys.argv:
        M, N, K = 5, 16, 40
        KT = K + 1
        x = torch.randn(H, M * 32, K * 32)
        w = torch.randn(H, K * 32, N * 32) * 0.03
        b = torch.randn(H, N * 32) * 0.3
        if "r5" in sys.argv:                                     # weights and bias as one multiplier pass reads them
            import enc_qkv
            w, b = enc_qkv.round_bits(w, 5).float(), enc_qkv.round_bits(b, 5).float()
        if "x7" in sys.argv:                                     # x rounded to 7 significant bits
            import enc_qkv
            x = enc_qkv.round_bits(x, 7).float()
        if "x6" in sys.argv:
            import enc_qkv
            x = enc_qkv.round_bits(x, 6).float()
        x1 = torch.zeros(H, M * 32, KT * 32); x1[:, :, :K * 32] = x; x1[:, :, K * 32] = 1.0
        w1 = torch.zeros(H, KT * 32, N * 32); w1[:, :K * 32] = w; w1[:, K * 32] = b
        X = put(x1.reshape(1, 1, H * M * 32, KT * 32), BF16, r.hs(KT * 32, M * 32))
        W = put(w1.reshape(1, 1, H * KT * 32, N * 32), BFP8, r.hs(N * 32, KT * 32))
        OUT = put(torch.zeros(1, 1, H * M * 32, N * 32), BFP8 if "o8" in sys.argv else BF16, r.hs(N * 32, M * 32))
        pre = ttnn.to_torch(X).double().reshape(H, M * 32, KT * 32) @ ttnn.to_torch(W).double().reshape(H, KT * 32, N * 32)
        for v in names:
            try:
                gelu = VARIANTS[v][3]
                d1, d9 = desc(r, v, 1, M, N, KT, FID, [X, W, OUT]), desc(r, v, 9, M, N, KT, FID, [X, W, OUT])
                ttnn.generic_op([X, W, OUT], d1)
                o = ttnn.to_torch(OUT).double().reshape(H, M * 32, N * 32)
                ref = exact_gelu(pre) if gelu else pre
                t1, t9 = trace_us(lambda: ttnn.generic_op([X, W, OUT], d1)), trace_us(lambda: ttnn.generic_op([X, W, OUT], d9))
                gn = float((o * ref).sum() / (ref * ref).sum()) - 1
                print(f"RES time {v:20s} rel.err vs exact {rel(o, ref):.5f} gain {gn:+.5f} (max abs {float((o - ref).abs().max()):.4f}); "
                      f"launch x1 {t1:7.1f} us, x9 {t9:7.1f} us -> {(t9 - t1) / 8:6.1f} us per fc1", flush=True)
            except Exception as e:  # noqa
                errmsg(v, e)
        for t in (X, W, OUT):
            ttnn.deallocate(t)

    # ---------------- phase 2: the routine's own error ----------------
    if "noerr" not in sys.argv:
        M, N = 8, 4
        K = 3 * N
        KT = K + 1
        npc = M * 32 * N * 32                                    # values per core
        tot = H * npc
        grid = torch.linspace(-8, 8, tot // 2, dtype=torch.float64)
        gen = torch.Generator().manual_seed(1)
        nrm = torch.randn(tot - tot // 2, generator=gen, dtype=torch.float64)
        xt = torch.cat([grid, nrm]).float().reshape(H, M * 32, N * 32)
        hi = xt.to(torch.bfloat16).float(); mid = (xt - hi).to(torch.bfloat16).float(); lo = (xt - hi - mid).to(torch.bfloat16).float()
        x1 = torch.zeros(H, M * 32, KT * 32)
        w1 = torch.zeros(H, KT * 32, N * 32)
        eye = torch.eye(32)
        for n in range(N):
            for j, part in enumerate((hi, mid, lo)):
                k = 3 * n + j
                x1[:, :, k * 32:(k + 1) * 32] = part[:, :, n * 32:(n + 1) * 32]
                w1[:, k * 32:(k + 1) * 32, n * 32:(n + 1) * 32] = eye
        x1[:, :, K * 32] = 1.0                                   # bias step: ones times a zero bias row
        X = put(x1.reshape(1, 1, H * M * 32, KT * 32), BF16, r.hs(KT * 32, M * 32))
        W = put(w1.reshape(1, 1, H * KT * 32, N * 32), BFP8, r.hs(N * 32, KT * 32))
        OUT = put(torch.zeros(1, 1, H * M * 32, N * 32), F32, r.hs(N * 32, M * 32))
        hifi4 = ttnn.MathFidelity.HiFi4

        def run(v):
            ttnn.generic_op([X, W, OUT], desc(r, v, 1, M, N, KT, hifi4, [X, W, OUT]))
            return ttnn.to_torch(OUT).double().reshape(-1)
        xd = run("fp32_1x4_none")
        print(f"RES err DEST x vs target: max abs diff {float((xd - xt.double().reshape(-1)).abs().max()):.2e}", flush=True)
        ex = exact_gelu(xd)
        half = tot // 2
        if "out8" in sys.argv:                                   # how does the packer get from fp32 DEST to 8 bits?
            OUT8 = put(torch.zeros(1, 1, H * M * 32, N * 32), BFP8, r.hs(N * 32, M * 32))
            ttnn.generic_op([X, W, OUT8], desc(r, "fp32_1x4_none", 1, M, N, KT, hifi4, [X, W, OUT8]))
            o8 = ttnn.to_torch(OUT8).double().reshape(-1, 16)    # one row of 16 = one exponent
            x8 = xd.reshape(H, M * 32, N * 32).reshape(-1, 16)
            step = torch.ldexp(torch.ones(1, dtype=torch.float64), torch.frexp(x8.abs().amax(1, keepdim=True))[1] - 7)
            dm = (o8.abs() - x8.abs()) / step                    # change of the magnitude in units of the 7-bit step
            near = (o8 - torch.round(x8 / step).clamp(-127, 127) * step).abs().max()
            trunc = (o8 - torch.trunc(x8 / step) * step).abs().max()
            print(f"RES pack8: magnitude change / step: mean {float(dm.mean()):+.4f}, min {float(dm.min()):+.3f}, max {float(dm.max()):+.3f}; "
                  f"max |stored - nearest| {float(near):.2e}, max |stored - truncated| {float(trunc):.2e}", flush=True)
            torch.save({"x": x8, "o": o8}, "/work/cache/pack8.pt")       # for pack8_study.py
            ttnn.deallocate(OUT8)
        for v in names:
            if VARIANTS[v][3] == 0 or VARIANTS[v][4] == 7 or any("FG_REP" in f for f in VARIANTS[v][5]):
                continue
            try:
                o = run(v)
                e = o - ex
                ob = o.float().to(torch.bfloat16).double()
                eb = ob - ex
                s = []
                for sl in (slice(0, half), slice(half, tot)):
                    q = e[sl]
                    s.append(f"max {float(q.abs().max()):.2e} mean {float(q.mean()):+.1e} rms {float(q.pow(2).mean().sqrt()):.1e}")
                print(f"RES err {v:20s} grid: {s[0]} | N01: {s[1]} | N01 after bf16: mean {float(eb[half:].mean()):+.1e} "
                      f"rms {float(eb[half:].pow(2).mean().sqrt()):.1e}; nonfinite {int((~torch.isfinite(o)).sum())}", flush=True)
            except Exception as e:  # noqa
                errmsg(v, e)
except Exception as e:  # noqa
    import traceback
    print(f"ERR {type(e).__name__}: {str(e)[:1500]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
