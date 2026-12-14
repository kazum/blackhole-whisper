"""Probe of the building blocks of the merged decoder-layer program (kernels/prim_compute.cpp).

  cd /tt && python3 /work/prim_probe.py
"""
import os, sys, time
import numpy as np
import torch
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S

BF16, BFP8, F32, TILE, RM = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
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
    H, K, N, CT = r.n, 1280, 64, 2
    x = torch.randn(K) * 2.0 + 0.3
    w = torch.randn(H, K, N) * 0.05
    put = lambda host, dtype, mem, layout=TILE: ttnn.from_torch(host, dtype=dtype, layout=layout, device=dev, memory_config=mem)
    xd = torch.zeros(1, H, 1, 2048); xd[..., :K] = x
    X = put(xd, BF16, r.hs(2048, 1), RM)                                      # dense, 4096 B per core
    W = put(w.reshape(1, H, K, N), BFP8, r.hs(N, K))
    I = put(torch.eye(32).reshape(1, 1, 32, 32).expand(1, H, 32, 32).contiguous(), BFP8, r.hs(32))
    ONES = put(torch.ones(1, H, 32, 32), BFP8, r.hs(32))
    STAT = put(torch.zeros(1, H, 32, 96), F32, r.hs(96))
    OD = put(torch.zeros(1, H, 1, 256), BF16, r.hs(256, 1), RM)
    tcb = ttnn.cb_descriptor_from_sharded_tensor
    CB_XT, CB_XF, CB_W, CB_I, CB_STAT, CB_OD, CB_ONES = range(7)
    own = [2 * i for i in range(H)]
    xb = ttnn.to_torch(X).float().reshape(H, 2048)[0, :K]                     # x as the card holds it (bfloat16)
    ref_mm = torch.einsum("k,hkn->hn", xb, w) + torch.stack([xb[64 * i:64 * i + 64] for i in range(H)])

    def desc(rep_stats=1, rep_tr=1, rep_mm=1, sq_mode=0, pack_mode=0):
        cxt, cxf, cod = tcb(CB_XT, X), tcb(CB_XF, X), tcb(CB_OD, OD)
        cxt.format_descriptors = [ttnn.CBFormatDescriptor(CB_XT, BF16, 64, ttnn.TileDescriptor(1, 32))]
        cxf.format_descriptors = [ttnn.CBFormatDescriptor(CB_XF, BF16, 2048, ttnn.TileDescriptor(32, 32))]
        cod.format_descriptors = [ttnn.CBFormatDescriptor(CB_OD, BF16, 64, ttnn.TileDescriptor(1, 32))]
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                                           fp32_dest_acc_en=True, dst_full_sync_en=True)
        named = [("cb_xt", CB_XT), ("cb_xf", CB_XF), ("cb_w", CB_W), ("cb_i", CB_I), ("cb_stat", CB_STAT), ("cb_od", CB_OD), ("cb_ones", CB_ONES),
                 ("kt", K // 32), ("ct", CT), ("rep_stats", rep_stats), ("rep_tr", rep_tr), ("rep_mm", rep_mm), ("own", 0), ("sq_mode", sq_mode), ("pack_mode", pack_mode)]
        kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/prim_compute.cpp", core_ranges=r.cores,
                                    compile_time_args=[], named_compile_time_args=named,
                                    runtime_args=[(c, [OD.buffer_address()]) for c in r.core_list], config=cfg)]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[cxt, cxf, tcb(CB_W, W), tcb(CB_I, I), tcb(CB_STAT, STAT), cod, tcb(CB_ONES, ONES)])

    run = lambda d: ttnn.generic_op([X, W, I, ONES, OD, STAT], d)
    for name, kw in (("matmul rows_to_addr", dict(rep_stats=0, rep_tr=0)), ("matmul tiny cb", dict(rep_stats=0, rep_tr=0, pack_mode=1)),
                     ("all", dict(pack_mode=1))):
        try:
            for t in (STAT, OD):
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.zeros(tuple(t.shape)), dtype=t.dtype, layout=t.layout), t)
            run(desc(**kw)); ttnn.synchronize_device(dev)
            st = ttnn.to_torch(STAT).float().reshape(H, 32, 3, 32)
            od = ttnn.to_torch(OD).float().reshape(H, 256)
            s2, s1 = float((xb * xb).sum()), float(xb.sum())
            print(f"RES {name}: stat tiles [0,0] on core 0/7: sumsq {st[0, 0, 0, 0]:.3f} {st[7, 0, 0, 0]:.3f} (ref {s2:.3f}); "
                  f"sum {st[0, 0, 1, 0]:.3f} {st[7, 0, 1, 0]:.3f} (ref {s1:.3f}); x@xT {st[0, 0, 2, 0]:.3f} {st[7, 0, 2, 0]:.3f} (ref {s2:.3f}); "
                  f"other elements of the stat tiles max |v| {float(st[:, :, :, 1:].abs().max()):.3f} / rows>0 {float(st[:, 1:].abs().max()):.3f}", flush=True)
            # the probe uses own = tile 0 on every core: residual x[0:64]
            ref0 = torch.einsum("k,hkn->hn", xb, w) + xb[:64]
            print(f"RES {name}: dense out rel.err vs float32 {rel(od[:, :64], ref0):.5f} (matmul only would be "
                  f"{rel(od[:, :64], ref0 - xb[:64]):.5f}); bytes after the 64 values max |v| {float(od[:, 64:].abs().max()):.3f}", flush=True)
            print("RES   od[3, 0:40:4]", [round(float(v), 2) for v in od[3, 0:40:4]], "ref", [round(float(v), 2) for v in ref0[3, 0:40:4]], flush=True)
        except Exception as e:  # noqa
            lines = [l.strip() for l in str(e).splitlines() if l.strip()]
            msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(e))
            i = lines.index(msg) if msg in lines else 0
            print(f"ERR {name}: {type(e).__name__}: {' | '.join(lines[i:i+8])[:1800]}", flush=True)
    if "time" in sys.argv:
        for name, a, b in (("stats", dict(rep_stats=1, rep_tr=0, rep_mm=0), dict(rep_stats=9, rep_tr=0, rep_mm=0)),
                           ("transpose", dict(rep_stats=0, rep_tr=1, rep_mm=0), dict(rep_stats=0, rep_tr=9, rep_mm=0)),
                           ("matmul+residual+pack", dict(rep_stats=0, rep_tr=0, rep_mm=1, pack_mode=1), dict(rep_stats=0, rep_tr=0, rep_mm=9, pack_mode=1))):
            try:
                d1, d9 = desc(**a), desc(**b)
                t1, t9 = trace_us(lambda: run(d1)), trace_us(lambda: run(d9))
                print(f"RES time {name}: launch with 1 {t1:.2f} us, with 9 {t9:.2f} us -> {(t9 - t1) / 8:.2f} us each", flush=True)
            except Exception as e:  # noqa
                print(f"ERR time {name}: {str(e)[:600]}", flush=True)
except Exception as e:  # noqa
    import traceback
    print(f"ERR {type(e).__name__}: {str(e)[:1500]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
