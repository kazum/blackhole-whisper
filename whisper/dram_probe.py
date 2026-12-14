"""How fast can worker cores read from DRAM? (kernels/dram_probe.cpp)

  cd /tt && python3 /work/dram_probe.py [grid=11x10] [page=34816] [kb=348] [q=2] [mode=noc0|noc1|both|checker] ...
Every core of the grid reads kb kilobytes as pages of `page` bytes (each page of the tensor is read by one core;
pages go round-robin over the DRAM banks), q requests in flight. mode: which data movement processor / NoC reads
(both = the two processors of a core read half each; checker = NoC 0 on even cores, NoC 1 on odd ones).
Several values per key (page=1088,8704) are swept. Time = trace slope (1 vs 3 launches); ticks = per-core duration.
"""
import itertools, os, sys, time
import numpy as np
import torch
import ttnn
sys.path.insert(0, "/work")
import sram_decoder as S
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

HERE = os.path.dirname(os.path.abspath(__file__))
U32, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
opt = dict(grid="11x10", page="34816", kb="348", q="2", mode="noc0")
opt.update(a.split("=", 1) for a in sys.argv[1:])
DM = lambda p: ttnn.DataMovementConfigDescriptor(
    processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[p],
    noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[p], noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    for grid, page, kb, q, mode in itertools.product(*(opt[k].split(",") for k in ("grid", "page", "kb", "q", "mode"))):
        gx, gy = (int(v) for v in grid.split("x"))
        page, q = int(page), int(q)
        r = S.Ring(dev, gx, gy, 0, 0)
        n = max(1, int(kb) * 1024 // page)                    # pages per core
        nproc = 2 if mode == "both" else 1
        n_each = n // nproc
        words = 16 + nproc * q * page // 4
        scr = ttnn.allocate_tensor_on_device(ttnn.TensorSpec([1, r.n, 1, words], U32, RM, r.hs(words, 1)), dev)
        t = ttnn.allocate_tensor_on_device(ttnn.TensorSpec([1, 1, r.n * n, page // 4], U32, RM, ttnn.DRAM_MEMORY_CONFIG), dev)
        ct = list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        kd = []
        for who in range(nproc):
            if mode in ("checker", "rows", "cols"):
                odd = {"checker": lambda c: (c.x + c.y) % 2, "rows": lambda c: c.y >= gy // 2, "cols": lambda c: c.x >= gx // 2}[mode]
                sets = [(0, [c for c in r.core_list if not odd(c)]), (1, [c for c in r.core_list if odd(c)])]
            else:
                sets = [({"noc0": 0, "noc1": 1, "both": who}[mode], r.core_list)]
            for p, cl in sets:
                rng = ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in cl})
                rt = [(c, [r.core_list.index(c) * n + who * n_each, n_each, scr.buffer_address(), t.buffer_address()]) for c in cl]
                kd.append(ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/dram_probe.cpp", core_ranges=rng, compile_time_args=ct,
                                                named_compile_time_args=[("page", page), ("q", q), ("who", who)],
                                                runtime_args=rt, config=DM(p)))
        prog = ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[])
        run = lambda: ttnn.generic_op([t, scr], prog)
        run(); ttnn.synchronize_device(dev)
        tk = (ttnn.to_torch(scr).to(torch.int64).reshape(r.n, words)[:, :4] & 0xFFFFFFFF).numpy()
        dur = ((tk[:, 1] - tk[:, 0]) & 0xFFFFFFFF) / 1350.0
        res = []
        for reps in (1, 3):
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(reps):
                run()
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.synchronize_device(dev)
            ts = []
            for _ in range(30):
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                ts.append(time.perf_counter() - t0)
            ttnn.release_trace(dev, tid)
            res.append(float(np.median(ts)))
        us = (res[1] - res[0]) / 2 * 1e6
        mb = r.n * n_each * nproc * page / 1e6
        print(f"RES grid {grid} mode {mode} page {page} q {q}: {mb:6.2f} MB, {us:7.1f} us/launch = {mb / us * 1e3:6.0f} GB/s; "
              f"per-core ticks median {np.median(dur):6.1f} max {dur.max():6.1f} us -> {mb / dur.max() * 1e3:6.0f} GB/s", flush=True)
        ttnn.deallocate(t); ttnn.deallocate(scr)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    print(f"ERR {type(e).__name__}: {' | '.join(lines[:6])[:1500]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-5:], flush=True)
ttnn.close_mesh_device(dev)
