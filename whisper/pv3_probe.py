"""p @ V + sum as one matmul with three output columns over a nine-plane in1 layout (kernels/pv3_probe.cpp).

  cd /tt && python3 /work/pv3_probe.py [reps=4] [mode=0]
Resident artificial p (16x32 views of 13 bfloat16 tiles, rows 0-3 used) and four layers' V (bfloat8_b) on the 20
attention cores. A = today (ct = 2 from contiguous V, then p @ ones2), B = ct = 3 from the planes
V3l V2l V1l V0l ones V0r V1r V2r V3r with column stride 48 * d. Prints bit equality of the three float32 output tiles
A vs B per layer, the error against a host reference, and the math thread's time per run.
mode=1: B without restoring the stride (shows whether the following A then reads wrong tiles).
"""
import os, sys
import torch
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S
import fused as FU

A = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
REPS, MODE = int(A.get("reps", 4)), int(A.get("mode", 0))
RUNS = [tuple(int(x) for x in rr.split(",")) for rr in A.get("runs", "").split("/") if rr]   # mode=2: start,stride/...
BF16, BFP8, F32, U32, TILE = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32, ttnn.uint32, ttnn.TILE_LAYOUT
H, NK, NG = 20, 1536, 12
torch.manual_seed(0)

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192)
try:
    r = S.Ring(dev, 10, 2, 0, 2)
    put = lambda host, dtype, w: ttnn.from_torch(host, dtype=dtype, layout=TILE, device=dev, memory_config=r.hs(w, host.shape[2]))
    p = torch.zeros(1, H, 32, 13 * 32)
    for t in range(NG):
        p[:, :, :4, t * 32:(t + 1) * 32] = torch.rand(H, 4, 32) * torch.rand(H, 4, 1)
    p = p.to(torch.bfloat16).float()
    vs = [torch.randn(1, H, NK, 64) * (0.5 + l) for l in range(4)]
    planes = torch.zeros(1, H, 9 * NK, 32)
    for d in range(1, 5):
        planes[:, :, (4 - d) * NK:(5 - d) * NK] = vs[d - 1][..., :32]
        planes[:, :, (4 + d) * NK:(5 + d) * NK] = vs[d - 1][..., 32:]
    planes[:, :, 4 * NK:5 * NK] = 1.0
    o2 = torch.zeros(1, H, 32, 64); o2[:, :, :, :32] = 1.0
    P = put(p, BF16, 13 * 32)
    VT = [put(v, BFP8, 64) for v in vs]
    PL = put(planes, BFP8, 32)
    O2 = put(o2, BFP8, 64)
    OUT = put(torch.zeros(1, H, 32, 24 * 32), F32, 24 * 32)
    TS = put(torch.zeros(1, H, 32, 32, dtype=torch.int32), U32, 32)
    print("RES addresses (B): P", P.buffer_address(), "V", [v.buffer_address() for v in VT], "PL", PL.buffer_address(), "O2", O2.buffer_address(), "OUT", OUT.buffer_address(), "TS", TS.buffer_address(), flush=True)
    vq = [ttnn.to_torch(v).float() for v in VT]            # V as the device holds it (bfloat8_b)

    tcb = ttnn.cb_descriptor_from_sharded_tensor
    cbs = [FU._alias(i, P, 32 * i, NG * 2048, page=2048, tile=(16, 32)) for i in range(4)]
    cbs += [tcb(4 + l, VT[l]) for l in range(4)] + [tcb(8, PL), tcb(9, O2), tcb(10, OUT)]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                                       fp32_dest_acc_en=True, dst_full_sync_en=True)
    kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/pv3_probe.cpp", core_ranges=r.cores,
                                compile_time_args=[REPS, MODE], defines=[("FP32_DEST_ACC_EN", "1")],
                                runtime_args=[(c, [TS.buffer_address(), len(RUNS)] + [x for rr in RUNS for x in rr]) for c in r.core_list], config=cfg)]
    prog = ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)
    ttnn.generic_op([P, OUT], prog)
    ttnn.synchronize_device(dev)
    out = ttnn.to_torch(OUT).float().reshape(H, 32, 24, 32)       # [head, row, tile, col]
    ts = ttnn.to_torch(TS).to(torch.int64).reshape(H, 32, 32) & 0xFFFFFFFF
    # raw word w of the tile -> (row, col)
    words = torch.stack([ts[:, (w // 512) * 16 + (w % 256) // 16, ((w // 256) % 2) * 16 + w % 16] for w in range(32 * REPS)], 1)
    dur = ((words[:, 1::2] - words[:, 0::2]) & 0xFFFFFFFF).float()           # [head, run]
    if A.get("dump"):
        torch.save(dict(p=p, pl=ttnn.to_torch(PL).float(), out=out, vq=vq), A["dump"])
    if MODE == 2:
        plt = ttnn.to_torch(PL).float()[0].reshape(H, 432, 32, 32)
        for n_, (st, sd) in enumerate(RUNS):
            res = []
            for j in range(3):
                t0 = st + j * sd
                x = plt[:, t0:t0 + NG].reshape(H, NG * 32, 32)
                want = (p[0, :, 0:1, :].reshape(H, 1, -1)[..., :0] if False else
                        torch.cat([p[0, :, 0, t * 32:(t + 1) * 32] for t in range(NG)], -1)[:, None] @ x)[:, 0]
                g = out[:, 0, n_ * 3 + j]
                res.append(f"col {j} tiles {t0}..{t0 + NG - 1} (16B units {PL.buffer_address() // 16 + t0 * 68}..): rel.err {float((g - want).norm() / want.norm()):.2e}")
            print(f"RES start {st} stride {sd} ({sd * 68} units): " + "; ".join(res), flush=True)
    for d in (range(1, 5) if MODE != 2 else ()):
        ra, rb = 2 * (d - 1), 2 * (d - 1) + 1
        a, b = out[:, :, ra * 3:ra * 3 + 3], out[:, :, rb * 3:rb * 3 + 3][:, :, [0, 2, 1]]   # B's DEST: [V-left, sum, V-right]
        # host reference of rows 0-3 (view i row 0 = score row i)
        v = vq[d - 1][0]                                                 # [H, NK, 64]
        pr = torch.stack([torch.cat([p[0, :, i, t * 32:(t + 1) * 32] for t in range(NG)], -1) for i in range(4)], 1)  # [H,4,384]
        # output row 0 = sum over views i of (p row i) @ (V rows of key chunk i): attention over all 1536 keys
        ref = torch.zeros(H, 65)
        for i in range(4):
            ref[:, :64] += (pr[:, i:i + 1] @ v[:, i * NG * 32:(i + 1) * NG * 32])[:, 0]
            ref[:, 64] += pr[:, i].sum(-1)
        got = lambda o: torch.cat([o[:, 0, 0], o[:, 0, 1], o[:, 0, 2]], -1)   # row 0 of the 3 tiles
        rel = lambda x, y: float((x - y).norm() / y.norm())
        ga, gb = got(a), got(b)
        print(f"RES d={d}: A vs B bit-identical {torch.equal(a.view(torch.int32), b.view(torch.int32))} "
              f"(rows 0-15: {torch.equal(a[:, :16].contiguous().view(torch.int32), b[:, :16].contiguous().view(torch.int32))}); "
              f"max |A-B| {float((a - b).abs().max()):.3g}; row 0 vs host ref ([p@V | sum]): "
              f"A {rel(ga[:, :64], ref[:, :64]):.2e}/{rel(ga[:, 64], ref[:, 64]):.2e} "
              f"B {rel(gb[:, :64], ref[:, :64]):.2e}/{rel(gb[:, 64], ref[:, 64]):.2e}; "
              f"time per run (cycles, mean of 20 cores, reps 2..): A {float(dur[:, (2 * (d - 1)) * REPS + 1:(2 * (d - 1) + 1) * REPS].mean()):.0f} "
              f"B {float(dur[:, (2 * (d - 1) + 1) * REPS + 1:(2 * (d - 1) + 2) * REPS].mean()):.0f} "
              f"(first rep A {float(dur[:, (2 * (d - 1)) * REPS].mean()):.0f} B {float(dur[:, (2 * (d - 1) + 1) * REPS].mean()):.0f})", flush=True)
except Exception as e:  # noqa
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+8])[:1800]}", flush=True)
    import traceback
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
