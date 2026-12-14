"""Matmul program-config sweep for the 4 encoder matmul shapes (random data, activations L1 interleaved, weights
DRAM bf16, as in enc_variants impl=fast). Time = trace of 10 back-to-back runs, executed 7x, median / 10.
  cd /tt && python3 /work/mm_sweep.py [shape ...]"""
import sys, time, itertools
import numpy as np
import torch
import ttnn

S, D = 1500, 1280
SHAPES = {"qkv": (D, 3 * D, ttnn.bfloat8_b, None), "out_proj": (D, D, ttnn.bfloat16, None),
          "fc1": (D, 4 * D, ttnn.bfloat16, "gelu"), "fc2": (4 * D, D, ttnn.bfloat16, None)}
names = sys.argv[1:] or list(SHAPES)
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=100000000)
g = dev.compute_with_storage_grid_size()
L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
HF2 = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False,
                                             packer_l1_acc=True)
LO = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False,
                                            packer_l1_acc=True)


def timeit(fn, K=10, N=7):
    o = fn(); ttnn.synchronize_device(dev)   # an invalid config fails here, before any trace is open
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    try:
        for _ in range(K):
            ttnn.deallocate(fn())
    finally:
        ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(N):
        t0 = time.perf_counter(); ttnn.execute_trace(dev, tid, cq_id=0, blocking=True); ts.append(time.perf_counter() - t0)
    ttnn.release_trace(dev, tid)
    return float(np.median(ts)) / K * 1e6, o


torch.manual_seed(0)
FP32 = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True,
                                              packer_l1_acc=True)
for spec in names:
    name, _, mode = spec.partition(":")
    Kd, N, odt, act = SHAPES[name]
    x = torch.randn(1, 1, S, Kd) * (0.3 if name == "fc2" else 1.0)
    w = torch.randn(Kd, N) / Kd ** 0.5
    b = torch.randn(N) * 0.1
    ref = x[0, 0] @ w + b
    if act:
        ref = torch.nn.functional.gelu(ref)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
    tw = ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)
    tb = ttnn.from_torch(b.reshape(1, N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)
    cfg = LO if name == "qkv" else HF2
    if mode == "fp32":
        cfg = FP32
    lim = 4 if mode == "fp32" else 8
    Mt, Kt, Nt = -(-S // 32), Kd // 32, N // 32

    def run(pc):
        kw = dict(bias=tb, memory_config=L1, dtype=odt, compute_kernel_config=cfg)
        if pc is None:
            kw["core_grid"] = ttnn.CoreGrid(y=g.y, x=g.x)
            if act:
                kw["activation"] = act
        else:
            kw["program_config"] = pc
        return lambda: ttnn.linear(tx, tw, **kw)

    cands = [("auto", None)]
    for rows, cols in [(10, 11), (10, 10), (10, 8), (10, 5), (5, 11), (12, 10), (11, 10), (8, 10), (6, 10), (4, 10)]:
        tr = False
        if rows > g.y:      # transposed mcast: M on columns (x), N on rows (y)
            if cols > g.y or rows > g.x:
                continue
            tr = True
        pm, pn = -(-Mt // rows), -(-Nt // cols)
        r_used, c_used = -(-Mt // pm), -(-Nt // pn)
        for ibw in (2, 4, 5, 8, 10, 16, 20):
            if Kt % ibw:
                continue
            sbs = [(a, b) for a in range(1, pm + 1) for b in range(1, pn + 1) if pm % a == 0 and pn % b == 0 and a * b <= lim]
            top = max(a * b for a, b in sbs)
            for sh, sw in [s_ for s_ in sbs if s_[0] * s_[1] == top]:
                ga = ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 0.0) if act else None
                grid = ttnn.CoreCoord(r_used, c_used) if tr else ttnn.CoreCoord(c_used, r_used)
                pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=grid, in0_block_w=ibw, out_subblock_h=sh, out_subblock_w=sw,
                    per_core_M=pm, per_core_N=pn, transpose_mcast=tr, fused_activation=ga, fuse_batch=True)
                cands.append((f"{'T' if tr else ''}{r_used}x{c_used} pm{pm} pn{pn} ibw{ibw} sb{sh}x{sw}", pc))
    res = []
    for lab, pc in cands:
        try:
            us, o = timeit(run(pc))
            y = ttnn.to_torch(o).float()[0, 0, :S]
            ttnn.deallocate(o)
            err = float((y - ref).norm() / ref.norm())
            res.append((us, lab, err))
        except Exception as e:  # noqa
            msg = [l for l in str(e).splitlines() if "TT_FATAL" in l or "TT_THROW" in l] or [str(e).splitlines()[0]]
            res.append((1e9, lab, msg[0][:150]))
    res.sort(key=lambda r: r[0])
    auto = [r for r in res if r[1] == "auto"][0]
    print(f"SWEEP {spec}: {len(cands)} configs; auto {auto[0]:.1f} us err {auto[2]}", flush=True)
    for us, lab, err in res[:12]:
        print(f"SWEEP   {spec:8s} {us:7.1f} us  {lab:36s} err {err if isinstance(err, str) else f'{err*100:.3f}%'}", flush=True)
    fails = [r for r in res if r[0] >= 1e9]
    if fails:
        print(f"SWEEP   {name}: {len(fails)} failed, e.g. {fails[0][1]}: {fails[0][2]}", flush=True)
    for t in (tx, tw, tb):
        ttnn.deallocate(t)
ttnn.close_mesh_device(dev)
