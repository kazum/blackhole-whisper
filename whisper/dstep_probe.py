"""What one step of the decoder's matmuls costs (kernels/dstep_compute.cpp): a 1x32 slice of x times one 8-bit
32x32 weight tile, 20 cores, operands resident.

  cd /tt && python3 /work/dstep_probe.py [ct=6,2] [reps=1,33]
"""
import os, sys, time
import numpy as np
import torch
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S

BF16, BFP8, TILE, RM = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
args = dict(a.split("=") for a in sys.argv[1:])
CTS = [int(v) for v in args.get("ct", "6,2").split(",")]
R0, R1 = (int(v) for v in args.get("reps", "1,33").split(","))
# wfmt=bfp4: the weight tiles as 4-bit block floats (576 B per tile instead of 1088): does the
# unpacker get through them faster?
WFMT = {"bfp8": BFP8, "bfp4": ttnn.bfloat4_b}[args.get("wfmt", "bfp8")]          # (ttnn has no 2-bit block float)
VARS = [int(v) for v in args.get("vars", "0,1,2,3").split(",")]
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600, trace_region_size=64 << 20)
rel = lambda a, b: float((a - b).norm() / b.norm())


def trace_us(fn, n=40, iters=40):
    fn(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append(time.perf_counter() - t)
    ttnn.release_trace(dev, tid)
    return float(np.median(ts)) / n * 1e6


try:
    torch.manual_seed(0)
    r = S.Ring(dev, 10, 2, 0, 0)
    H, K = r.n, 1280
    put = lambda host, dtype, mem, layout=TILE: ttnn.from_torch(host, dtype=dtype, layout=layout, device=dev, memory_config=mem)
    x = torch.randn(K) * 2.0 + 0.3
    xd = torch.zeros(1, H, 1, 2048); xd[..., :K] = x
    X = put(xd, BF16, r.hs(2048, 1), RM)
    xb = ttnn.to_torch(X).float().reshape(H, 2048)[0, :K]
    OD = put(torch.zeros(1, H, 1, 256), BF16, r.hs(256, 1), RM)
    FULL = put(torch.zeros(1, H, 32, 32), BF16, r.hs(32))
    tcb = ttnn.cb_descriptor_from_sharded_tensor
    FID = {"hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi, "hifi4": ttnn.MathFidelity.HiFi4}
    for CT in CTS:
        N = 32 * CT
        w = torch.randn(H, K, N) * 0.05
        W = put(w.reshape(1, H, K, N), WFMT, r.hs(N, K))
        wb = ttnn.to_torch(W).float().reshape(H, K, N)
        ref = torch.einsum("k,hkn->hn", xb, wb)

        def desc(var, fid, rep, dump=0):
            cxt, cod = tcb(0, X), tcb(2, OD)
            cxt.format_descriptors = [ttnn.CBFormatDescriptor(0, BF16, 64, ttnn.TileDescriptor(1, 32))]
            cod.format_descriptors = [ttnn.CBFormatDescriptor(2, BF16, 64, ttnn.TileDescriptor(1, 32))]
            cfg = ttnn.ComputeConfigDescriptor(math_fidelity=FID[fid], math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True)
            named = [("cb_xt", 0), ("cb_w", 1), ("cb_od", 2), ("kt", K // 32), ("ct", CT), ("rep", rep), ("var", var), ("cb_full", 3), ("dump", dump)]
            kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/dstep_compute.cpp", core_ranges=r.cores, compile_time_args=[],
                                        named_compile_time_args=named, runtime_args=[(c, [OD.buffer_address()]) for c in r.core_list], config=cfg)]
            return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[cxt, tcb(1, W), cod, tcb(3, FULL)])

        run = lambda d: ttnn.generic_op([X, W, OD, FULL], d)
        outs = {}
        for fid in ("hifi2", "lofi"):
            for var in VARS:
                try:
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.zeros(1, H, 1, 256), dtype=BF16, layout=RM), OD)
                    run(desc(var, fid, 1, dump=1)); ttnn.synchronize_device(dev)
                    o = ttnn.to_torch(OD).float().reshape(H, 256)[:, :N].clone()
                    outs[(fid, var)] = o
                    same = "" if var == 0 else f"; same bits as var 0: {bool(torch.equal(o, outs[(fid, 0)]))}"
                    if var >= 2:
                        # where the rows are in DEST tile 0 (dumped as a 32x32 tile): [row, column]
                        f = ttnn.to_torch(FULL).float().reshape(H, 32, 32)
                        o0 = outs[(fid, 0)].reshape(H, CT, 32)
                        if var == 2:
                            d = torch.stack([torch.cat([f[:, 2 * j, :16], f[:, 2 * j + 1, :16]], 1) for j in range(CT)], 1)
                        else:
                            d = f[:, :CT, :]
                        same += f"; DEST rows same as var 0: {bool(torch.equal(d, o0))} (differing values {int((d != o0).sum())} of {d.numel()})"
                        if "show" in args and fid == "hifi2":
                            # every half row of the dumped tile of core 0 against every half row of var 0's result
                            halves = {f"t{j}{'lo' if h == 0 else 'hi'}": o0[0, j, 16 * h:16 * h + 16] for j in range(CT) for h in (0, 1)}
                            for rr in range(32):
                                for hh in (0, 1):
                                    v = f[0, rr, 16 * hh:16 * hh + 16]
                                    if float(v.abs().max()) == 0:
                                        continue
                                    m = [k for k, t in halves.items() if torch.equal(v, t)]
                                    near = min(halves.items(), key=lambda kt: float((v - kt[1]).norm()))
                                    print(f"RES   var {var}: DEST row {rr:2d} columns {16 * hh:2d}-{16 * hh + 15}: equals {m or '-'}; nearest {near[0]} "
                                          f"(rel. diff {float((v - near[1]).norm() / near[1].norm()):.3f}; ratio of norms {float(v.norm() / near[1].norm()):.3f})", flush=True)
                    d0, d1 = desc(var, fid, R0), desc(var, fid, R1)
                    t0, t1 = trace_us(lambda: run(d0)), trace_us(lambda: run(d1))
                    per = (t1 - t0) / (R1 - R0)
                    print(f"RES ct={CT} {args.get('wfmt', 'bfp8')} {fid} var {var}: rel.err vs float (stored operands) {rel(o, ref):.5f}{same}; launch with {R0} sweep(s) {t0:.2f} us, "
                          f"with {R1} {t1:.2f} us -> {per:.3f} us per sweep of {CT * K // 32} steps = {per / (CT * K // 32) * 1e3:.2f} ns "
                          f"({per / (CT * K // 32) * 1350:.1f} cycles) per step", flush=True)
                except Exception as e:  # noqa
                    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
                    msg = [l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l][:6] or lines[:4]
                    print(f"ERR ct={CT} {fid} var {var}: {type(e).__name__}: {' | '.join(msg)[:1500]}", flush=True)
        ttnn.deallocate(W)
except Exception as e:  # noqa
    import traceback
    print(f"ERR {type(e).__name__}: {str(e)[:1500]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
