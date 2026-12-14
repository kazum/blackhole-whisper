"""e7: the attention program (enc_sdpa.SdpaK, with the weight prefetch as in the encoder) under ENC_E7 modes:
output bits against "off" and time per call (trace), on random operands.
  cd /tt && python3 /work/e7_run.py [modes=off,last,full,xfer] [rounds=3] [nopf] [stamp] [cols=0,..]
stamp: per-call wall-clock stamps of the helpers (start, reads in, end) and of every core's prefetch (start, done)."""
import os, sys, time
import numpy as np
import torch
import ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enc_sdpa, enc_qkv, enc_fc1
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

args = sys.argv[1:]
opt = lambda name, default: next((a[len(name) + 1:] for a in args if a.startswith(name + "=")), default)
MODES = opt("modes", "off,last,full,xfer").split(",")
ROUNDS = int(opt("rounds", "3"))
if opt("cols", None) is not None:
    enc_sdpa.E7_COLS = [int(c) for c in opt("cols", "").split(",")]
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)


def trace_us(fn, reps=(10, 40), iters=15):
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
    KS = enc_qkv.QkvS(dev)
    put = lambda t, spec: ttnn.from_torch(t, dtype=spec.dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=spec.memory_config)
    q = put(torch.randn(list(KS.q_spec.shape)) * 0.6, KS.q_spec)
    # (K and V: the same arenas on all cores of a column, as the Q/K/V program leaves them; shard i = core (i % 10, i // 10))
    col = lambda shape: torch.randn([10, shape[2] // 100, shape[3]]).repeat(10, 1, 1).reshape(shape)
    ka = put(col(list(KS.ka_spec.shape)) * 0.6, KS.ka_spec)
    va = put(col(list(KS.va_spec.shape)), KS.va_spec)
    K1 = enc_fc1.Fc1K(dev)
    K1.begin()
    PRE = enc_fc1.Pre(dev)
    PRE.begin()
    wgf = ttnn.allocate_tensor_on_device(K1.wg_spec, dev)
    pf = None if "nopf" in args else (PRE, wgf, K1.tg.buffer_address(), enc_fc1.T_W, enc_fc1.T_ONE)
    SD = enc_sdpa.SdpaK(dev)
    mc = ttnn.create_sharded_memory_config((enc_fc1.M_MAX * 32, 4 * 32), core_grid=ttnn.CoreGrid(y=10, x=10),
                                           strategy=ttnn.ShardStrategy.BLOCK, orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                           use_height_and_width_as_shard_shape=True)
    enc_sdpa.E7_STAMP = "stamp" in args

    init = ttnn.ProgramDescriptor(kernels=[ttnn.KernelDescriptor(
        kernel_source=f"{os.path.dirname(os.path.abspath(__file__))}/kernels/efc1_init.cpp", core_ranges=K1.r.cores, compile_time_args=[],
        named_compile_time_args=[("tg_bytes", enc_fc1.TG_WORDS * 4), ("t_one", enc_fc1.T_ONE), ("swap", 0)],
        runtime_args=[(c, [K1.tg.buffer_address()]) for c in K1.r.core_list], config=enc_fc1.DM())], semaphores=[], cbs=[])

    def call():
        # (fc1's tags cleared as fc1 would: otherwise the prefetch finds its own tags of the call before)
        ttnn.generic_op([K1.tg, K1.tg], init)
        return SD(q, ka, va, mc, pf=pf)

    ref = None
    for m in MODES:
        enc_sdpa.E7 = m
        bits = []
        for rep in range(2):
            o = call()
            ttnn.synchronize_device(dev)
            bits.append(ttnn.to_torch(o).reshape(-1, 1280)[:1500].view(torch.int16).clone())
            ttnn.deallocate(o)
        if ref is None:
            ref = bits[0]
        d = lambda b: int((b != ref).any(1).sum())
        print(f"RES mode {m}: rows differing from {MODES[0]}: {d(bits[0])} / again {d(bits[1])}; non-finite "
              f"{int((~torch.isfinite(bits[0].view(torch.bfloat16).float())).sum())}", flush=True)
        if enc_sdpa.E7_STAMP:
            w = ttnn.to_torch(PRE.t).to(torch.int64).reshape(100, -1)[:, enc_fc1.SLOT // 4 + 8:enc_fc1.SLOT // 4 + 16] & 0xFFFFFFFF
            us = lambda v: v.float() / 1350.0
            ep = us((w[:, 5] - w[:, 4]) & 0xFFFFFFFF)
            print(f"RES   stamps: prefetch start -> processor 0 done (us) median {ep.median():.1f} max {ep.max():.1f}", flush=True)
            if m in ("full", "xfer"):
                for cx in range(10):
                    h = w[cx]                                  # core (cx, 0): its words 0..3 = the helper's
                    print(f"RES   helper {cx}: reads in {float(us((h[1] - h[0]) & 0xFFFFFFFF)):.1f} us, end {float(us((h[2] - h[0]) & 0xFFFFFFFF)):.1f}; "
                          f"helper start - core (cx,0) prefetch start {float(us((h[0] - h[4]) & 0xFFFFFFFF)) if h[0] >= h[4] else -float(us((h[4] - h[0]) & 0xFFFFFFFF)):.2f} us", flush=True)
    if "notime" not in args:
        res = {m: [] for m in MODES}
        for rd in range(ROUNDS):
            for m in (MODES if rd % 2 == 0 else MODES[::-1]):
                enc_sdpa.E7 = m
                res[m].append(trace_us(lambda: ttnn.deallocate(call())))
        for m in MODES:
            print(f"RES time per call, mode {m}: " + " ".join(f"{v:.2f}" for v in res[m]) + f" (median {np.median(res[m]):.2f} us)", flush=True)
except Exception:
    import traceback
    traceback.print_exc()
ttnn.close_mesh_device(dev)
