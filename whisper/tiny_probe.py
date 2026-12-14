"""Probe: a one-row vector as 1x32 tiles instead of 32x32 tiles on the in0 side of the block matmul.

  cd /tt && python3 /work/tiny_probe.py
x (1280 values) sits on every core of a 20-core ring, W [1280 x 64 per core] is resident 8-bit. The kernel runs the
40-step matmul REP times; the time per matmul is the slope over REP (so launch overhead drops out).
"""
import os, sys, time
import numpy as np
import torch
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S

BF16, BFP8, TILE, RM = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600, trace_region_size=64 << 20)
rel = lambda a, b: float((a - b).norm() / b.norm())


def trace_us(fn, reps=(20, 60), iters=25):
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


try:
    torch.manual_seed(0)
    r = S.Ring(dev, 10, 2, 0, 0)
    H, K = r.n, 1280
    for CT in (2, 6):
        N = CT * 32
        x = torch.randn(K) * 2.0
        w = torch.randn(H, K, N) * 0.05
        ref = torch.einsum("k,hkn->hn", x, w)
        put = lambda host, dtype, mem, layout=TILE: ttnn.from_torch(host, dtype=dtype, layout=layout, device=dev, memory_config=mem)
        W = put(w.reshape(1, H, K, N), BFP8, r.hs(N, K))
        xf = torch.zeros(1, H, 32, K); xf[:, :, 0] = x
        X_FULL = put(xf[:, :, :1], BF16, r.hs(K))                                   # 32x32 tiles, data in row 0
        X_ROW = put(x.reshape(1, 1, 1, K).expand(1, H, 1, K).contiguous(), BF16, r.hs(K, 1), RM)   # 1280 values in a row
        OUT = put(torch.zeros(1, H, 1, N), BF16, r.hs(N))
        tcb = ttnn.cb_descriptor_from_sharded_tensor
        CB_X, CB_W, CB_O = 0, 1, 2

        def desc(tiny, rep, flags=()):
            if tiny:
                cx = tcb(CB_X, X_ROW)
                cx.format_descriptors = [ttnn.CBFormatDescriptor(CB_X, BF16, 64, ttnn.TileDescriptor(1, 32))]
            else:
                cx = tcb(CB_X, X_FULL)
            cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                                               fp32_dest_acc_en=True, dst_full_sync_en=True)
            kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/tiny_mm_compute.cpp", core_ranges=r.cores,
                                        compile_time_args=[], defines=[(f, "1") for f in flags],
                                        named_compile_time_args=[("cb_x", CB_X), ("cb_w", CB_W), ("cb_out", CB_O), ("kt", K // 32),
                                                                 ("ct", CT), ("rep", rep)],
                                        runtime_args=[(c, [0]) for c in r.core_list], config=cfg)]
            return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[cx, tcb(CB_W, W), tcb(CB_O, OUT)])

        for name, tiny, flags in (("32x32 tiles, row MOP", False, ("TM_ROW_MOP",)), ("32x32 tiles", False, ()), ("1x32 tiles", True, ())):
            try:
                xin = X_ROW if tiny else X_FULL
                d1, d9 = desc(tiny, 1, flags), desc(tiny, 9, flags)
                ttnn.generic_op([xin, W, OUT], d1)
                o = ttnn.to_torch(OUT).float().reshape(H, N)
                t1, t9 = trace_us(lambda: ttnn.generic_op([xin, W, OUT], d1)), trace_us(lambda: ttnn.generic_op([xin, W, OUT], d9))
                print(f"RES {K}x{N} per core, x as {name}: rel.err {rel(o, ref):.5f}; launch with 1 matmul {t1:.2f} us, 9 matmuls "
                      f"{t9:.2f} us -> {(t9 - t1) / 8:.2f} us per matmul", flush=True)
            except Exception as e:  # noqa
                lines = [l.strip() for l in str(e).splitlines() if l.strip()]
                msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(e))
                i = lines.index(msg) if msg in lines else 0
                print(f"ERR {name}: {type(e).__name__}: {' | '.join(lines[i:i+6])[:1400]}", flush=True)
        for t in (W, X_FULL, X_ROW, OUT):
            ttnn.deallocate(t)
except Exception as e:  # noqa
    import traceback
    print(f"ERR {type(e).__name__}: {str(e)[:1500]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
