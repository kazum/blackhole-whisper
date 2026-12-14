"""Layer norm fused into the gather matmul (kernels/gmm_ln_compute.cpp): one ring of 20 cores, checked against torch
and against tt-metal's layer norm + our fused matmul, timed inside a trace.

  cd /tt && python3 /work/ln_fuse_probe.py [flag=NAME ...]
"""
import os, sys, time
import numpy as np
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sram_decoder as S
import fused as FU

FLAGS = tuple(a.split("=")[1] for a in sys.argv[1:] if a.startswith("flag=")) or ("GMM_ROW_MOP",)
BF16, BFP8, TILE = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.TILE_LAYOUT
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600, trace_region_size=64 << 20)
pcc = lambda a, b: float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])
rel = lambda a, b: float((a - b).norm() / b.norm())
row = lambda t, n: ttnn.to_torch(t).float().reshape(-1, n)[0]


def trace_us(fn, reps=(40, 120), iters=25):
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
    K, EPS = 1280, 1e-5
    one = torch.zeros(1, r.n, 32, 32); one[:, :, 0, 0] = 1.0
    ONE = r._put(one, (1, r.n, 32, 32), BF16, r.hs(32))
    ONES = r._put(torch.ones(1, r.n, 32, 32), (1, r.n, 32, 32), BF16, r.hs(32))
    ln_k = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                  fp32_dest_acc_en=False, packer_l1_acc=False)
    ln_pc = ttnn.LayerNormShardedMultiCoreProgramConfig(compute_with_storage_grid_size=[r.gx, r.gy], subblock_w=2, block_h=1,
                                                        block_w=2, inplace=False)
    spec = lambda n: ttnn.TensorSpec([1, 1, 1, n], BF16, TILE, r.ws(n // r.n))
    for name, N, act, xs in (("qkv", 3840, None, (3.0, 0.7)), ("cq", 1280, None, (20.0, -4.0)), ("fc1+gelu", 5120, FU.GELU, (8.0, 2.5))):
        xt = torch.randn(K) * xs[0] + xs[1]
        xt[::97] *= 6.0                                           # a few large entries, as real streams have
        wt, bt = torch.randn(K, N) * 0.05 + 0.01, torch.randn(N) * 0.2
        y = (xt - xt.mean()) / torch.sqrt(xt.var(unbiased=False) + EPS)
        ref = y @ wt + bt
        if act is not None:
            ref = torch.nn.functional.gelu(ref)
        x, w, wc, b = r.vec(xt), r.weight(wt), r.weight(FU.center_rows(wt)), r.vec(bt)

        def two():                                                # tt-metal layer norm, then our fused matmul (today)
            z = ttnn.layer_norm(x, residual_input_tensor=None, weight=None, bias=None, epsilon=EPS, program_config=ln_pc,
                                memory_config=r.ws(64), compute_kernel_config=ln_k)
            o = ttnn.allocate_tensor_on_device(spec(N), dev)
            ttnn.generic_op([z, w, o], FU.gather_mm(dev, r.cores, r.core_list, z, w, o, kernels=FU.OURS, one=ONE, extras=[b],
                                                    activation=act, partials=False, flags=("GELU_ROW", "GMM_ROW_MOP")))
            ttnn.deallocate(z)
            return o

        out = ttnn.allocate_tensor_on_device(spec(N), dev)
        desc = FU.gather_mm(dev, r.cores, r.core_list, x, wc, out, kernels=FU.OURS_LN, one=ONE, extras=[b], activation=act,
                            partials=False, flags=FLAGS, ln=dict(eps=EPS, ones=ONES))
        fused = lambda: ttnn.generic_op([x, wc, out], desc)
        o = two(); a = row(o, N); ttnn.deallocate(o)
        fused(); g = row(out, N)
        raw = ttnn.to_torch(r.view(out, (1, 1, 32, N), r.ws(N // r.n))).float().reshape(32, N)
        print(f"RES {name} 1280x{N}: layer norm + fused matmul rel.err {rel(a, ref):.5f} PCC {pcc(a, ref):.6f} | all fused rel.err "
              f"{rel(g, ref):.5f} PCC {pcc(g, ref):.6f} | scale ratio fused/ref {float((g @ ref) / (ref @ ref)):.5f} | "
              f"padding rows max |v| {float(raw[1:].abs().max()):.3g}", flush=True)

        def two_run():
            ttnn.deallocate(two())
        print(f"RES {name} 1280x{N}: layer norm + fused matmul {trace_us(two_run):.2f} us | all fused {trace_us(fused):.2f} us", flush=True)
        for t in (x, w, wc, b, out):
            ttnn.deallocate(t)
except Exception as e:  # noqa
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+8])[:1800]}", flush=True)
    import traceback
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
