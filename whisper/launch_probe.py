"""Probe: what a program launch costs on the encoder's 10 x 10 grid, and what it depends on.

  cd /tt && python3 /work/launch_probe.py [tests=a,b,...]
Programs of empty kernels (kernels/empty_cmp.cpp, empty_dm.cpp), captured 10 and 30 times in a trace; us per launch from
the difference of the two traces' blocking execution times (median of 15), as the encoder's tests do. Variants:
  none      compute + 2 data movement kernels, no arguments, no buffers
  dm2/dm1/cmp   only the two data movement kernels / one / only the compute kernel
  uniq      runtime arguments of their own for every core (3 compute, 21 per data movement kernel: as eqs2_dm.cpp)
  common    the same numbers of words as common runtime arguments
  cbs       no arguments, 10 circular buffers
  full      uniq + cbs (what the encoder's programs look like to the dispatcher)
  commonc   common + cbs
"""
import os, sys, time
import numpy as np
import torch
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S

args = sys.argv[1:]
opt = lambda name, d, cast=str: next((cast(a_[len(name) + 1:]) for a_ in args if a_.startswith(name + "=")), d)
TESTS = opt("tests", "none,dm2,dm1,cmp,uniq,common,cbs,full,commonc").split(",")
NA_C, NA_D = opt("nac", 3, int), opt("nad", 21, int)

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600, trace_region_size=4 << 20)
U32, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
r = S.Ring(dev, 10, 10, 0, 0)
buf = ttnn.from_torch(torch.zeros(1, r.n, 1, 64, dtype=torch.int32), dtype=U32, layout=RM, device=dev, memory_config=r.hs(64, 1))
DM = lambda p: ttnn.DataMovementConfigDescriptor(
    processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[p],
    noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[p], noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
CFG = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True,
                                   dst_full_sync_en=False)


def prog(kinds, uniq=False, common=False, ncb=0, only=None, n_all=None, cores=None, tag="0", spin=0):
    kd = []
    for k in kinds:
        n = n_all or (NA_C if k == "cmp" else NA_D)
        kw = {}
        if uniq and (only is None or k in only):
            kw["runtime_args"] = [(c, [c.x * 100 + c.y + i for i in range(n)]) for c in r.core_list[:cores]]
        elif uniq and common:
            kw["common_runtime_args"] = list(range(n))
        elif False:
            kw["runtime_args"] = [(c, [c.x * 100 + c.y + i for i in range(n)]) for c in r.core_list]
        if common:
            kw["common_runtime_args"] = list(range(n))
        if k == "cmp":
            kd.append(ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/empty_cmp.cpp", core_ranges=r.cores,
                                            compile_time_args=[], named_compile_time_args=[], defines=[("VARIANT", tag)], config=CFG, **kw))
        else:
            kd.append(ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/empty_dm.cpp", core_ranges=r.cores,
                                            compile_time_args=[], named_compile_time_args=[], defines=[("PROC", k[-1]), ("VARIANT", tag)] + ([("SPIN", str(spin))] if spin else []),
                                            config=DM(int(k[-1])), **kw))
    cbs = [ttnn.CBDescriptor(total_size=2048, core_ranges=r.cores,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)])
           for i in range(ncb)]
    return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)


def trace_us(fn, reps=(10, 30), iters=15):
    fn(); ttnn.synchronize_device(dev)
    out = []
    for n in reps:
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
        out.append(float(np.median(ts)))
    return (out[1] - out[0]) / (reps[1] - reps[0]) * 1e6


def crta():
    """common runtime arguments on a program-cache hit; the coordinates a kernel knows"""
    noc = {(c.x, c.y): dev.worker_core_from_logical_core(c) for c in r.core_list}
    for val in (111, 222, 333):
        kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/crta_check.cpp", core_ranges=r.cores, compile_time_args=[],
                                    named_compile_time_args=[], defines=[], config=DM(0),
                                    common_runtime_args=[buf.buffer_address(), val] + [val + 1000 * i for i in range(10)])]
        ttnn.generic_op([buf, buf], ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[]))
        ttnn.synchronize_device(dev)
        w = ttnn.to_torch(buf).to(torch.int64).reshape(r.n, 64)[:, :8]
        ok_v = bool((w[:, 0] == val).all())
        ok_l = all(int(w[i, 1]) == c.x and int(w[i, 2]) == c.y for i, c in enumerate(r.core_list))
        ok_p = all(int(w[i, 3]) == noc[(c.x, c.y)].x and int(w[i, 4]) == noc[(c.x, c.y)].y for i, c in enumerate(r.core_list))
        ok_p1 = all(int(w[i, 5]) == noc[(c.x, c.y)].x and int(w[i, 6]) == noc[(c.x, c.y)].y for i, c in enumerate(r.core_list))
        ok_t = all(int(w[i, 7]) == val + 1000 * c.x for i, c in enumerate(r.core_list))
        print(f"RES crta value {val}: common argument seen by all cores {ok_v}; logical x, y = the core's {ok_l}; "
              f"my_x/my_y[0] = worker_core_from_logical_core {ok_p}, [1] {ok_p1}; table by logical x {ok_t}; "
              f"core 0 {w[0].tolist()}, core 37 {w[37].tolist()}", flush=True)


if "crta" in TESTS:
    try:
        crta()
    except Exception as ex:
        print("ERR", type(ex).__name__, str(ex)[:800], flush=True)
    TESTS.remove("crta")
ALL = ("cmp", "dm0", "dm1")
V = {"none": (ALL, {}), "dm2": (("dm0", "dm1"), {}), "dm1": (("dm0",), {}), "cmp": (("cmp",), {}),
     "uniq": (ALL, dict(uniq=True)), "common": (ALL, dict(common=True)), "cbs": (ALL, dict(ncb=10)),
     "full": (ALL, dict(uniq=True, ncb=10)), "commonc": (ALL, dict(common=True, ncb=10)),
     "u_cmp": (ALL, dict(uniq=True, ncb=10, only=("cmp",))), "u_dm0": (ALL, dict(uniq=True, ncb=10, only=("dm0",))),
     "u_dm": (ALL, dict(uniq=True, ncb=10, only=("dm0", "dm1"))),
     "u_1w": (ALL, dict(uniq=True, ncb=10, n_all=1)), "u_60w": (ALL, dict(uniq=True, ncb=10, n_all=60)),
     "u_20c": (ALL, dict(uniq=True, ncb=10, cores=20)), "u_50c": (ALL, dict(uniq=True, ncb=10, cores=50)),
     "c_60w": (ALL, dict(common=True, ncb=10, n_all=60)),
     "mix": (ALL, dict(uniq=True, common=True, ncb=10, only=("dm0",))),
     # the same behind kernels that run for 10 / 40 us: is the argument write hidden by the previous program's run?
     "s10_u": (ALL, dict(uniq=True, ncb=10, spin=13500)), "s10_c": (ALL, dict(common=True, ncb=10, spin=13500)),
     "s40_u": (ALL, dict(uniq=True, ncb=10, spin=54000)), "s40_c": (ALL, dict(common=True, ncb=10, spin=54000)),
     "s40_n": (ALL, dict(spin=54000)),
     # circular buffers are set up by the core's firmware between two kernels: not hidden
     "s10_0": (ALL, dict(spin=13500)), "s10_b10": (ALL, dict(spin=13500, ncb=10)), "s10_b20": (ALL, dict(spin=13500, ncb=20)),
     "s10_b32": (ALL, dict(spin=13500, ncb=32)), "b20": (ALL, dict(ncb=20)), "b32": (ALL, dict(ncb=32))}
try:
    for t in TESTS:
        kinds, kw = V[t]
        p = prog(kinds, tag=str(sorted(V).index(t) + 1), **kw)     # (the program cache does not see the argument counts)
        us = [trace_us(lambda: ttnn.generic_op([buf, buf], p)) for _ in range(2)]
        print(f"RES {t:8s} kernels {'+'.join(kinds):12s} {kw}: {us[0]:.2f} / {us[1]:.2f} us per launch", flush=True)
except Exception as ex:
    import traceback
    print("ERR", type(ex).__name__, str(ex)[:1500], flush=True)
    print("ERR at:", [f"{f.name}:{f.lineno}" for f in traceback.extract_tb(ex.__traceback__)][-6:], flush=True)
ttnn.close_mesh_device(dev)
