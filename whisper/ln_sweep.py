"""Layer norm / add on the 1500x1280 residual stream: interleaved L1 vs sharded layouts (random data).
Time = trace of 10 runs, executed 7x, median / 10.   cd /tt && python3 /work/ln_sweep.py"""
import time
import numpy as np
import torch
import ttnn

S, D = 1500, 1280
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=50000000)
g = dev.compute_with_storage_grid_size()
L1 = ttnn.L1_MEMORY_CONFIG
LN = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)


def timeit(fn, K=10, N=7):
    o = fn(); ttnn.synchronize_device(dev)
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
x = torch.randn(1, 1, S, D) * 0.5
x[..., 7] *= 100
r = torch.randn(1, 1, S, D) * 0.5
w, b = torch.randn(D) * 0.2 + 1, torch.randn(D) * 0.1
ref = torch.nn.functional.layer_norm(x[0, 0], (D,), w, b, eps=1e-5)
tw = ttnn.from_torch(w.reshape(1, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
tb = ttnn.from_torch(b.reshape(1, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
xi = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
ri = ttnn.from_torch(r, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)


def report(lab, fn, refv):
    try:
        us, o = timeit(fn)
        y = ttnn.to_torch(ttnn.to_memory_config(o, ttnn.DRAM_MEMORY_CONFIG)).float()[0, 0, :S]
        err = float((y - refv).norm() / refv.norm())
        print(f"LN {lab:44s} {us:7.1f} us  err {err*100:.3f}%", flush=True)
        return o
    except Exception as e:  # noqa
        msg = [l for l in str(e).splitlines() if "TT_FATAL" in l or "TT_THROW" in l] or [str(e).splitlines()[0]]
        print(f"LN {lab:44s} FAILED {msg[0][:200]}", flush=True)


report("layer_norm interleaved L1", lambda: ttnn.layer_norm(xi, weight=tw, bias=tb, memory_config=L1, compute_kernel_config=LN), ref)
report("add interleaved L1", lambda: ttnn.add(xi, ri, memory_config=L1), x[0, 0] + r[0, 0])

for rows, cols, ph in [(10, 10, None), (10, 8, None), (8, 10, 1536), (8, 8, 1536), (6, 10, 1536), (12, 10, 1536)]:
    Sp = ph or S
    Mt = -(-Sp // 32)
    bh = -(-Mt // rows)
    rows_used = -(-Mt // bh)
    bw = (D // 32) // cols
    tr = rows_used > g.y
    grid = ttnn.CoreGrid(y=cols, x=rows_used) if tr else ttnn.CoreGrid(y=rows_used, x=cols)
    lab = f"block {rows_used}x{cols} shard {bh}x{bw} tiles" + (f" padded {Sp}" if ph else "") + (" (col major)" if tr else "")
    try:
        mc = ttnn.create_sharded_memory_config((bh * 32, bw * 32), core_grid=grid, strategy=ttnn.ShardStrategy.BLOCK,
                                               orientation=ttnn.ShardOrientation.COL_MAJOR if tr else ttnn.ShardOrientation.ROW_MAJOR,
                                               use_height_and_width_as_shard_shape=True)
        xx = torch.nn.functional.pad(x, (0, 0, 0, Sp - S)) if ph else x
        rr = torch.nn.functional.pad(r, (0, 0, 0, Sp - S)) if ph else r
        xs = ttnn.from_torch(xx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
        rs = ttnn.from_torch(rr, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
        sbw = max(d_ for d_ in range(1, 9) if bw % d_ == 0)
        pc = ttnn.LayerNormShardedMultiCoreProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, grid.y),
                                                         subblock_w=sbw, block_h=bh, block_w=bw, inplace=False)
        report(lab + " LN", lambda: ttnn.layer_norm(xs, weight=tw, bias=tb, memory_config=mc, program_config=pc,
                                                    compute_kernel_config=LN), ref)
        report(lab + " add", lambda: ttnn.add(xs, rs, memory_config=mc), x[0, 0] + r[0, 0])
        report(lab + " interleaved->sharded", lambda: ttnn.to_memory_config(xi, mc) if not ph else ttnn.to_memory_config(xs, L1), x[0, 0])
        ttnn.deallocate(xs); ttnn.deallocate(rs)
    except Exception as e:  # noqa
        msg = [l for l in str(e).splitlines() if "TT_FATAL" in l or "TT_THROW" in l] or [str(e).splitlines()[0]]
        print(f"LN {lab:44s} FAILED {msg[0][:200]}", flush=True)
ttnn.close_mesh_device(dev)
