"""Probe: what one trace replay costs on the device, and what it depends on.

  cd /tt && python3 /work/replay_probe.py [tests=a,b,...] [n=200] [spin=27000]
A trace holds k copies of one program P (kernels/rp_dm.cpp on both data movement processors, the first one spinning
`spin` wall-clock ticks; kernels/rp_cmp.cpp on compute) on a 10 x 10 grid. n replays are queued back to back with
execute_trace(blocking=False) and the time to the end of a final synchronize is divided by n: T(k). With identical
programs a replay sends P's binaries once (later copies find them resident), so T(k) = R + k * L, and the replay's own
cost is R = 2 T(1) - T(2) (L = the spin + a launch inside a trace). Variant "+rd": after every replay a non-blocking
from_device of a 2 x 16 int32 DRAM tensor and a record_event, the event two replays back waited for (as the
pipeline's loop does; "+ev": the event alone). The host time spent queueing (before the synchronize) is printed so that a host-bound case shows.
Tests (first program's properties):
  base   unique runtime arguments on all 100 cores (21 words per data movement kernel, 3 compute), 10 CBs
  common the same words as common runtime arguments
  c20    unique arguments on 20 cores only (kernels still on 100)
  b6k    base + 6 KB of extra text in each of the 5 binaries (~30 KB per program, like a decoder layer)
  b6c    b6k with common arguments
  nocb   base without CBs
  g20    the whole program on 20 cores (2 x 10)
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
TESTS = opt("tests", "base,common,c20,b6k,b6c,nocb,g20").split(",")
N = opt("n", 200, int)
SPIN = opt("spin", 27000, int)
KS = [int(x) for x in opt("ks", "1,2").split(",")]
MODES = [int(x) for x in opt("modes", "0,1,2").split(",")]     # 0 plain, 1 + record_event, 2 + from_device + record_event
MN = {0: "plain", 1: "+ev", 2: "+rd"}

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192, trace_region_size=16 << 20)
U32, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
R100 = S.Ring(dev, 10, 10, 0, 0)
R20 = S.Ring(dev, 10, 2, 0, 0)
DM = lambda p: ttnn.DataMovementConfigDescriptor(
    processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[p],
    noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[p], noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
CFG = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True,
                                   dst_full_sync_en=False)
small = ttnn.from_torch(torch.zeros(2, 16, dtype=torch.int32), dtype=U32, layout=RM).to(dev, ttnn.DRAM_MEMORY_CONFIG)
LOGW = 2048                                     # words per core of the stamp log
TPU = 1350.0                                    # wall-clock ticks per us


def mklog(r):
    z = torch.zeros(1, 1, r.n * 32, 64, dtype=torch.int32)
    return ttnn.from_torch(z, dtype=U32, layout=RM, device=dev, memory_config=r.hs(64, 32)), \
        ttnn.from_torch(z, dtype=U32, layout=RM)


LOGS = {}


def readlog(r):
    w = ttnn.to_torch(LOGS[r.n][0]).to(torch.int64).reshape(r.n, LOGW) & 0xffffffff
    c = int(w[0, 0])
    assert bool((w[:, 0] == c).all()), "cores logged different counts"
    st = w[:, 2:2 + 2 * c:2]
    en = w[:, 3:3 + 2 * c:2]
    return st.min(0).values, en.max(0).values, st[0], en[0]


def prog(r, uniq=True, common=False, ncb=10, rta_cores=None, bloat=0, tag="0"):
    kd = []
    if r.n not in LOGS:
        LOGS[r.n] = mklog(r)
    for k in ("cmp", "dm0", "dm1"):
        n = 3 if k == "cmp" else 21
        kw = {}
        if uniq:
            kw["runtime_args"] = [(c, [c.x * 100 + c.y + i for i in range(n)]) for c in r.core_list[:rta_cores]]
        if common:
            kw["common_runtime_args"] = list(range(n))
        if k == "dm0":
            kw["common_runtime_args"] = [LOGS[r.n][0].buffer_address()] + kw.get("common_runtime_args", [])
        defs = [("VARIANT", tag)] + ([("BLOAT", str(bloat))] if bloat else [])
        if k == "cmp":
            kd.append(ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/rp_cmp.cpp", core_ranges=r.cores,
                                            compile_time_args=[], named_compile_time_args=[], defines=defs, config=CFG, **kw))
        else:
            defs = defs + [("PROC", k[-1])] + ([("SPIN", str(SPIN)), ("STAMP", "1")] if k == "dm0" else [])
            kd.append(ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/rp_dm.cpp", core_ranges=r.cores,
                                            compile_time_args=[], named_compile_time_args=[], defines=defs,
                                            config=DM(int(k[-1])), **kw))
    cbs = [ttnn.CBDescriptor(total_size=2048, core_ranges=r.cores,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)])
           for i in range(ncb)]
    return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)


def run(tid, rd, r, k, reps=5):
    out, host = [], []
    for rep in range(reps):
        ttnn.synchronize_device(dev)
        if rep == reps - 1:
            ttnn.copy_host_to_device_tensor(LOGS[r.n][1], LOGS[r.n][0])
            ttnn.synchronize_device(dev)
        pend = []
        t0 = time.perf_counter()
        for j in range(N):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            if rd:
                pend.append((ttnn.from_device(small, blocking=False, cq_id=0) if rd == 2 else None, ttnn.record_event(dev, 0)))
                if len(pend) > 2:
                    h, ev = pend.pop(0)
                    ttnn.event_synchronize(ev)
        t1 = time.perf_counter()
        ttnn.synchronize_device(dev)
        t2 = time.perf_counter()
        out.append((t2 - t0) / N * 1e6)
        host.append((t1 - t0) / N * 1e6)
    st, en, st0, en0 = readlog(r)
    g = ((st[1:] - en[:-1]) & 0xffffffff).double() / TPU          # first start of program i+1 - last end of program i
    g = g[20:]                                                    # (skip the first replays)
    idx = torch.arange(20, 20 + len(g))
    cross = g[(idx % k) == k - 1]                                 # gaps across a replay boundary
    inner = g[(idx % k) != k - 1]
    dur = ((en - st) & 0xffffffff).double()[20:] / TPU
    q = lambda x: f"{float(x.median()):.2f} [{float(x.min()):.2f}-{float(x.max()):.2f}]" if len(x) else "-"
    return float(np.median(out[1:])), float(np.median(host[1:])), q(cross), q(inner), q(dur)


V = {"base": dict(), "common": dict(uniq=False, common=True), "c20": dict(rta_cores=20), "b6k": dict(bloat=1536),
     "b6c": dict(uniq=False, common=True, bloat=1536), "nocb": dict(ncb=0), "g20": dict(r="g20")}
try:
    for t in TESTS:
        kw = dict(V[t])
        r = R20 if kw.pop("r", None) == "g20" else R100
        p = prog(r, tag=str(sorted(V).index(t) + 1), **kw)
        fn = lambda: ttnn.generic_op([small, small], p)
        fn(); ttnn.synchronize_device(dev)
        res = {}
        for k in KS:
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(k):
                fn()
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.synchronize_device(dev)
            for rd in MODES:
                res[(k, rd)] = run(tid, rd, r, k)
                print(f"STAMP {t:7s} k {k} {MN[rd]}: gap across replays {res[(k, rd)][2]} us, "
                      f"inside a trace {res[(k, rd)][3]} us, program (first start .. last end) {res[(k, rd)][4]} us", flush=True)
            ttnn.release_trace(dev, tid)
        line = []
        for rd in MODES:
            t1, t2 = res[(1, rd)][0], res[(2, rd)][0]
            line.append(f"{MN[rd]}: T1 {t1:.2f} T2 {t2:.2f} (host {res[(1, rd)][1]:.1f}/{res[(2, rd)][1]:.1f}) "
                        f"L {t2 - t1:.2f} R {2 * t1 - t2:.2f}")
        print(f"RES {t:7s} spin {SPIN} n {N}: " + " | ".join(line), flush=True)
except Exception as ex:
    import traceback
    print("ERR", type(ex).__name__, str(ex)[:1500], flush=True)
    print("ERR at:", [f"{f.name}:{f.lineno}" for f in traceback.extract_tb(ex.__traceback__)][-6:], flush=True)
ttnn.close_mesh_device(dev)
