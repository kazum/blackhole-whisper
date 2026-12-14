"""Probe: how much of the encoder fc1's GELU can hide behind the matmul (compute only, everything resident).

  cd /tt && python3 /work/fc1_probe.py [variant ...]
One core's share of the encoder fc1 (`fast8`): in0 5 x 40 tiles (bfloat16), in1 40 x 16 tiles (8-bit), 80 output
tiles, + bias, tanh GELU; HiFi2. tt-metal's program takes 181.8 us for it (93.7 us without the activation). Here the
operands sit in L1 on each of 4 cores and kernels/fc1p_compute.cpp runs the fc1 REP times per launch; time per fc1 =
(launch with 9 - launch with 1) / 8, each launch time a trace slope. No data movement is included.
"""
import os, sys, time
import numpy as np
import torch
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S

BF16, BFP8, TILE = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.TILE_LAYOUT
M, N, K = 5, 16, 40                    # output tile rows / columns per core, inner tiles (+ 1 for the bias)
# options: m=16 n=5 (other block shape), swap (in0 8-bit, in1 bfloat16: the weights on the SrcB side), fid=hifi2|hifi3|hifi4
OPT = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
M, N = int(OPT.get("m", M)), int(OPT.get("n", N))
SWAP = "swap" in sys.argv[1:]
X8 = SWAP or "x8" in sys.argv[1:]          # in0 stored 8-bit
W16 = SWAP or "w16" in sys.argv[1:]        # in1 stored bfloat16
TR = "tr" in sys.argv[1:]                  # in1 tiles stored transposed, the matmul's transpose flag set
tt_ = lambda t, R, C: t.reshape(t.shape[0], R, 32, C, 32).transpose(2, 4).reshape(t.shape[0], R * 32, C * 32)   # every tile transposed
FID = {"hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3, "hifi4": ttnn.MathFidelity.HiFi4, "lofi": ttnn.MathFidelity.LoFi}[OPT.get("fid", "hifi2")]
KT = K + 1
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


# name: (fp32 accumulation, RT, CT, gelu mode, fast gelu, flags)
VARIANTS = {
    "bf16_5x1_none": (False, 5, 1, 0, 0, ()),
    "bf16_5x1_pack": (False, 5, 1, 1, 0, ()),
    "bf16_5x1_math": (False, 5, 1, 2, 0, ()),
    "bf16_1x8_none": (False, 1, 8, 0, 0, ()),
    "bf16_1x8_pack": (False, 1, 8, 1, 0, ()),
    "bf16_1x4_pack": (False, 1, 4, 1, 0, ()),
    "bf16_5x1_none_rowmop": (False, 5, 1, 0, 0, ("FP_ROW_MOP",)),
    "bf16_5x1_pack_rowmop": (False, 5, 1, 1, 0, ("FP_ROW_MOP",)),
    "bf16_1x8_pack_rowmop": (False, 1, 8, 1, 0, ("FP_ROW_MOP",)),
    "bf16_5x1_none_loop": (False, 5, 1, 0, 0, ("FP_LOOP",)),
    "bf16_5x1_pack_fast": (False, 5, 1, 1, 1, ()),
    "fp32_1x4_none": (True, 1, 4, 0, 0, ()),
    "fp32_1x4_pack": (True, 1, 4, 1, 0, ()),
    "fp32_1x4_math": (True, 1, 4, 2, 0, ()),
    "fp32_1x2_pack": (True, 1, 2, 1, 0, ()),
    "fp32_1x4_pack_rowmop": (True, 1, 4, 1, 0, ("FP_ROW_MOP",)),
    "fp32_1x4_pack_fast": (True, 1, 4, 1, 1, ()),
    "fp32_4x1_none": (True, 4, 1, 0, 0, ()),
    "bf16_4x1_none": (False, 4, 1, 0, 0, ()),
    "fp32_2x1_none": (True, 2, 1, 0, 0, ()),
    "fp32_4x1_none_loop": (True, 4, 1, 0, 0, ("FP_LOOP",)),
    "fp32_4x1_pack_fast": (True, 4, 1, 1, 1, ()),
    "fp32_4x1_loop_td1": (True, 4, 1, 0, 0, ("FP_LOOP", "FP_TDEST=1")),
    "fp32_4x1_loop_td2": (True, 4, 1, 0, 0, ("FP_LOOP", "FP_TDEST=2")),
    "fp32_4x1_loop_td2_pack_fast": (True, 4, 1, 1, 1, ("FP_LOOP", "FP_TDEST=2")),
    "fp32_4x1_loop_pack_fast": (True, 4, 1, 1, 1, ("FP_LOOP",)),
    "fp32_2x1_td2": (True, 2, 1, 0, 0, ("FP_TDEST=2",)),
}
names = [a for a in sys.argv[1:] if a in VARIANTS] or list(VARIANTS)

try:
    torch.manual_seed(0)
    r = S.Ring(dev, 2, 2, 0, 0)
    H = r.n
    x = torch.randn(H, M * 32, K * 32)                           # a layer norm output
    w = torch.randn(H, K * 32, N * 32) * 0.03
    if SWAP:                                                     # in0 = the weights (8-bit), in1 = the activations
        x, w = torch.randn(H, M * 32, K * 32) * 0.03, torch.randn(H, K * 32, N * 32)
    b = torch.randn(H, N * 32) * 0.3
    x1 = torch.zeros(H, M * 32, KT * 32); x1[:, :, :K * 32] = x; x1[:, :, K * 32] = 1.0
    w1 = torch.zeros(H, KT * 32, N * 32); w1[:, :K * 32] = w; w1[:, K * 32] = b
    put = lambda host, dtype, mem: ttnn.from_torch(host, dtype=dtype, layout=TILE, device=dev, memory_config=mem)
    X = put(x1.reshape(1, 1, H * M * 32, KT * 32), BFP8 if X8 else BF16, r.hs(KT * 32, M * 32))
    W = put((tt_(w1, KT, N) if TR else w1).reshape(1, 1, H * KT * 32, N * 32), BF16 if W16 else BFP8, r.hs(N * 32, KT * 32))
    OUT = put(torch.zeros(1, 1, H * M * 32, N * 32), BF16, r.hs(N * 32, M * 32))
    xq = ttnn.to_torch(X).double().reshape(H, M * 32, KT * 32)
    wq = ttnn.to_torch(W).double().reshape(H, KT * 32, N * 32)
    if TR:
        wq = tt_(wq, KT, N)
    pre = xq @ wq                                                # with the stored (rounded) operands
    ref = {0: pre, 1: torch.nn.functional.gelu(pre, approximate="tanh"), 2: torch.nn.functional.gelu(pre, approximate="tanh")}
    exact = torch.nn.functional.gelu(pre)
    print(f"RES operands per core: in0 {M}x{KT} tiles{' 8-bit' if X8 else ''}, in1 {KT}x{N} tiles{'' if W16 else ' 8-bit'}, out {M * N} tiles, {OPT.get('fid', 'hifi2')}; "
          f"tanh GELU vs erf GELU on the reference: rel {rel(ref[1], exact):.5f}", flush=True)
    tcb = ttnn.cb_descriptor_from_sharded_tensor

    def desc(v, rep):
        fp32, rt, ct, gelu, fast, flags = VARIANTS[v]
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=FID, math_approx_mode=False,
                                           fp32_dest_acc_en=fp32, dst_full_sync_en=False)
        kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/fc1p_compute.cpp", core_ranges=r.cores,
                                    compile_time_args=[], defines=[("FP_GELU", str(gelu))] + [tuple((f + "=1").split("=")[:2]) for f in flags] + ([("FP_TR", "1")] if TR else []),
                                    named_compile_time_args=[("cb_in0", 0), ("cb_in1", 1), ("cb_out", 2), ("m", M), ("n", N),
                                                             ("kt", KT), ("rt", rt), ("ct", ct), ("fast", fast)],
                                    runtime_args=[(c, [rep]) for c in r.core_list], config=cfg)]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[tcb(0, X), tcb(1, W), tcb(2, OUT)])

    for v in names:
        try:
            gelu = VARIANTS[v][3]
            d1, d9 = desc(v, 1), desc(v, 9)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.zeros(1, 1, H * M * 32, N * 32), dtype=BF16, layout=TILE), OUT)
            ttnn.generic_op([X, W, OUT], d1)
            o = ttnn.to_torch(OUT).double().reshape(H, M * 32, N * 32)
            if any(f.startswith("FP_TDEST") for f in VARIANTS[v][5]):
                o = tt_(o, M, N)
            t1, t9 = trace_us(lambda: ttnn.generic_op([X, W, OUT], d1)), trace_us(lambda: ttnn.generic_op([X, W, OUT], d9))
            bad = (~torch.isfinite(o)) | ((o - ref[gelu]).abs() > 1.0)
            if bool(bad.any()):
                bt = bad.reshape(H, M, 32, N, 32).any(dim=2).any(dim=-1)        # per output tile
                print(f"RES {v:22s} bad elements {int(bad.sum())} of {bad.numel()}, bad tiles per core {[int(b.sum()) for b in bt]} of {M * N}; "
                      f"first bad tiles (m, n) on core 0: {[(int(i), int(j)) for i, j in bt[0].nonzero()[:8]]}; rel.err on the rest {rel(o[~bad], ref[gelu][~bad]):.5f}", flush=True)
            print(f"RES {v:22s} rel.err {rel(o, ref[gelu]):.5f} (max abs {float((o - ref[gelu]).abs().max()):.4f}); "
                  f"launch x1 {t1:7.1f} us, x9 {t9:7.1f} us -> {(t9 - t1) / 8:6.1f} us per fc1", flush=True)
        except Exception as e:  # noqa
            lines = [l.strip() for l in str(e).splitlines() if l.strip()]
            msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(e))
            i = lines.index(msg) if msg in lines else 0
            print(f"ERR {v}: {type(e).__name__}: {' | '.join(lines[i:i+6])[:1400]}", flush=True)
except Exception as e:  # noqa
    import traceback
    print(f"ERR {type(e).__name__}: {str(e)[:1500]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
