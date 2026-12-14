"""Custom-program probes for the SRAM decoder (ttnn.generic_op), one ring of 20 cores, random data.

  cd /tt && python3 /work/fuse_probe.py stock      # tt-metal's own gather kernels launched through generic_op
  cd /tt && python3 /work/fuse_probe.py extras     # our compute kernel: + bias, + bias + GELU, stream += matmul
Every case is checked against torch and against the stock op, then timed inside a trace (slope over repeats).
"""
import os, sys, time
import numpy as np
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sram_decoder as S
import fused as FU

SECTIONS = [a for a in sys.argv[1:] if "=" not in a] or ["stock"]
FLAGS = tuple(a.split("=")[1] for a in sys.argv[1:] if a.startswith("flag="))
BF16, BFP8, TILE = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.TILE_LAYOUT
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600, trace_region_size=64 << 20)


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def rel(a, b):
    return float((a - b).norm() / b.norm())


def trace_us(fn, reps=(40, 120), iters=25):
    """Time of one fn() inside a trace: slope between two repeat counts (removes the per-trace overhead)."""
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


def row(t, n):
    return ttnn.to_torch(t).float().reshape(-1, n)[0]


try:
    torch.manual_seed(0)
    r = S.Ring(dev, 10, 2, 0, 0)
    mm_k = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                                                  fp32_dest_acc_en=True, packer_l1_acc=True, dst_full_sync_en=True)
    out_spec = lambda n: ttnn.TensorSpec([1, 1, 1, n], BF16, TILE, r.ws(n // r.n))

    if "stock" in SECTIONS:
        for K, N in ((1280, 1280), (1280, 3840), (1280, 5120), (2560, 1280)):
            xt, wt = torch.randn(K) * 0.5, torch.randn(K, N) * 0.05
            x, w = r.vec(xt), r.weight(wt)
            ref = xt @ wt
            stock = lambda: ttnn.matmul(x, w, program_config=r.gather_cfg(K, N), memory_config=r.ws(N // r.n),
                                        compute_kernel_config=mm_k, dtype=BF16)
            y0 = stock()
            a = row(y0, N)
            out = ttnn.allocate_tensor_on_device(out_spec(N), dev)
            desc = FU.gather_mm(dev, r.cores, r.core_list, x, w, out)
            ttnn.generic_op([x, w, out], desc)
            b = row(out, N)
            print(f"RES stock-kernels {K}x{N}: stock op PCC {pcc(a, ref):.6f} | generic_op PCC {pcc(b, ref):.6f} "
                  f"| max |generic - stock| {float((a - b).abs().max()):.3e}", flush=True)
            ttnn.deallocate(y0)

            def f_stock():
                ttnn.deallocate(stock())
            t0 = trace_us(f_stock)
            t1 = trace_us(lambda: ttnn.generic_op([x, w, out], desc))
            print(f"RES stock-kernels {K}x{N}: stock op {t0:.2f} us | generic_op {t1:.2f} us", flush=True)
            for t in (x, w, out):
                ttnn.deallocate(t)

    if "extras" in SECTIONS:
        one_t = torch.zeros(1, r.n, 32, 32)
        one_t[:, :, 0, 0] = 1.0
        one = ttnn.from_torch(one_t, dtype=BF16, layout=TILE, device=dev, memory_config=r.hs(32))
        gelu = [ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 0.0)]
        for name, K, N, act, acc in (("qkv+b", 1280, 3840, None, False), ("fc1+b+gelu", 1280, 5120, FU.GELU, False),
                                     ("s+=o", 1280, 1280, None, True), ("s+=fc2half", 2560, 1280, None, True)):
            xt, wt, bt = torch.randn(K) * 0.5, torch.randn(K, N) * 0.05, torch.randn(N)
            x, w, b = r.vec(xt), r.weight(wt), r.vec(bt)
            ref = xt @ wt + bt
            if act is not None:
                ref = torch.nn.functional.gelu(ref)
            # today's sequence: matmul, then add (with the activation)
            y = ttnn.matmul(x, w, program_config=r.gather_cfg(K, N), memory_config=r.ws(N // r.n),
                            compute_kernel_config=mm_k, dtype=BF16)
            ttnn.add(y, b, output_tensor=y, activations=gelu if act is not None else [])
            a = row(y, N)
            ttnn.deallocate(y)
            if acc:      # b plays the stream: out = b, out += x @ w
                out = r.vec(bt)
                desc = FU.gather_mm(dev, r.cores, r.core_list, x, w, out, kernels=FU.OURS, one=one, extras=[out], partials=False, flags=FLAGS)
            else:
                out = ttnn.allocate_tensor_on_device(out_spec(N), dev)
                desc = FU.gather_mm(dev, r.cores, r.core_list, x, w, out, kernels=FU.OURS, one=one, extras=[b],
                                    activation=act, partials=False, flags=FLAGS)
            ttnn.generic_op([x, w, out], desc)
            g = row(out, N)
            print(f"RES {name} {K}x{N}: two stock ops rel.err {rel(a, ref):.5f} PCC {pcc(a, ref):.6f} | fused rel.err "
                  f"{rel(g, ref):.5f} PCC {pcc(g, ref):.6f} | fused vs stock rel {rel(g, a):.5f}", flush=True)

            def f_stock():
                y = ttnn.matmul(x, w, program_config=r.gather_cfg(K, N), memory_config=r.ws(N // r.n),
                                compute_kernel_config=mm_k, dtype=BF16)
                ttnn.add(y, b, output_tensor=y, activations=gelu if act is not None else [])
                ttnn.deallocate(y)
            t0 = trace_us(f_stock)
            t1 = trace_us(lambda: ttnn.generic_op([x, w, out], desc))
            print(f"RES {name} {K}x{N}: matmul + add {t0:.2f} us | fused {t1:.2f} us", flush=True)
            for t in (x, w, b, out):
                ttnn.deallocate(t)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error" in l.lower()), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+8])[:1500]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-6:], flush=True)
ttnn.close_mesh_device(dev)
