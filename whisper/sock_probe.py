"""Probe: ways to get two words per trace replay from the device to the host.
  cd /tt && python3 /work/sock_probe.py [n=200] [spin=27000] [cores=100]
One program (kernels/sock_dm.cpp) on a 10x10 ring stands in for a token step: every core spins `spin` ticks, then
core (0,0) bumps a step counter and writes [counter, value, device tick] into a 64-byte page. The trace holds that
one program; n replays are queued back to back, with the host consuming step j-2 after queueing step j (lookahead 2,
as the pipeline). Variants:
  plain : no reads (device time floor)
  rdev  : from_device(state, blocking=False) + record_event, event_synchronize two behind (the pipeline's way)
  sock  : the page goes through a ttnn.D2HSocket; the host reads it with read_tensor (blocks on pinned memory)
  poll  : the host polls the page in the core's L1 with ttnn.cluster.read_from_core until the counter arrives
Per variant: wall per replay, and the device period from the device ticks carried in the pages (sock, poll, rdev).
Latency: single replays on an idle device, time from execute_trace to the host holding the page (median of 40).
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
N = opt("n", 200, int)
SPIN = opt("spin", 27000, int)
NC = opt("cores", 100, int)
TPU = 1350.0
U32, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192, trace_region_size=64 << 20)
R = S.Ring(dev, 10, NC // 10, 0, 0)
ONE = S.Ring(dev, 1, 1, 0, 0)
DM = lambda p: ttnn.DataMovementConfigDescriptor(
    processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[p],
    noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[p], noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
small = ttnn.from_torch(torch.zeros(2, 16, dtype=torch.int32), dtype=U32, layout=RM).to(dev, ttnn.DRAM_MEMORY_CONFIG)


def l1_state():
    return ttnn.from_torch(torch.zeros(1, 1, 32, 64, dtype=torch.int32), dtype=U32, layout=RM, device=dev,
                           memory_config=ONE.hs(64, 32))


try:
    # translated coordinates of core (0,0) (for read_from_core): from the go-message probe kernel
    gbuf = l1_state()
    gk = ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/gomsg_dm.cpp", core_ranges=ONE.cores, compile_time_args=[],
                               named_compile_time_args=[], defines=[], config=DM(0),
                               common_runtime_args=[gbuf.buffer_address()])
    ttnn.generic_op([gbuf, gbuf], ttnn.ProgramDescriptor(kernels=[gk], semaphores=[], cbs=[]))
    ttnn.synchronize_device(dev)
    g = (ttnn.to_torch(gbuf).to(torch.int64).reshape(-1)[:12] & 0xffffffff).tolist()
    XY = (g[8], g[9])
    print(f"INFO core (0,0) translated xy {XY}", flush=True)

    sock = ttnn.D2HSocket(dev, ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 0), ttnn.CoreCoord(0, 0)), 1024)  # no IOMMU here: FIFO + 4 B must fit one 4 KB page
    sock.set_page_size(64)
    print(f"INFO D2HSocket ok: config at {sock.get_config_buffer_address():#x}, page {sock.get_page_size()}", flush=True)
    page = torch.zeros(16, dtype=torch.int32)

    def mkprog(mode, st):
        defs = [("SPIN", str(SPIN)), ("MODE", str(mode))]
        k = ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/sock_dm.cpp", core_ranges=R.cores, compile_time_args=[],
                                  named_compile_time_args=[], defines=defs, config=DM(0),
                                  common_runtime_args=[sock.get_config_buffer_address() if mode == 1 else 0,
                                                       st.buffer_address()])
        return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])

    def trace_of(p):
        fn = lambda: ttnn.generic_op([small, small], p)
        fn(); ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        fn()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.synchronize_device(dev)
        return tid

    st0 = l1_state()                       # state for mode 0 variants
    st1 = l1_state()                       # state for the socket variant
    t0_ = trace_of(mkprog(0, st0))
    t1_ = trace_of(mkprog(1, st1))
    # drain what the socket received during capture warm-up
    while sock.has_data():
        sock.read_tensor(page)
    st_addr0 = st0.buffer_address()

    def peek():
        return np.frombuffer(ttnn.cluster.read_from_core(0, XY[0], XY[1], st_addr0 + 64, 16), dtype=np.uint32)

    def counter0():
        return int(peek()[0])

    # cost of one read_from_core
    ts = []
    for _ in range(300):
        a = time.perf_counter(); peek(); ts.append(time.perf_counter() - a)
    print(f"INFO read_from_core 16 B: median {np.median(ts) * 1e6:.2f} us, p10 {np.percentile(ts, 10) * 1e6:.2f}, "
          f"p90 {np.percentile(ts, 90) * 1e6:.2f}", flush=True)
    ts = []
    for _ in range(300):
        a = time.perf_counter(); sock.has_data(); ts.append(time.perf_counter() - a)
    print(f"INFO D2HSocket.has_data (empty): median {np.median(ts) * 1e6:.3f} us", flush=True)

    def stream(var, reps=5):
        """n replays back to back; returns wall us/replay (median of reps-1), device period us, check string"""
        walls, periods, bad = [], [], 0
        for rep in range(reps):
            ttnn.synchronize_device(dev)
            ticks, cnts = [], []
            pend = []
            if var == "poll":
                base = counter0()
            a = time.perf_counter()
            for j in range(N):
                ttnn.execute_trace(dev, t1_ if var == "sock" else t0_, cq_id=0, blocking=False)
                if var == "rdev":
                    pend.append((ttnn.from_device(st0, blocking=False, cq_id=0), ttnn.record_event(dev, 0)))
                    if len(pend) > 2:
                        h, ev = pend.pop(0)
                        ttnn.event_synchronize(ev)
                        w = ttnn.to_torch(h).reshape(-1)
                        cnts.append(int(w[16])); ticks.append(int(w[18]) & 0xffffffff)
                elif var == "sock" and j >= 2:
                    sock.read_tensor(page)
                    cnts.append(int(page[0])); ticks.append(int(page[2]) & 0xffffffff)
                elif var == "poll" and j >= 2:
                    want = base + j - 1
                    while True:
                        v = peek()
                        if int(v[0]) - want >= 0:   # counters only grow
                            break
                    cnts.append(int(v[0])); ticks.append(int(v[2]))
            # consume the tail
            if var == "sock":
                for _ in range(2):
                    sock.read_tensor(page); cnts.append(int(page[0])); ticks.append(int(page[2]) & 0xffffffff)
            elif var == "rdev":
                for h, ev in pend:
                    ttnn.event_synchronize(ev)
                    w = ttnn.to_torch(h).reshape(-1)
                    cnts.append(int(w[16])); ticks.append(int(w[18]) & 0xffffffff)
            ttnn.synchronize_device(dev)
            b = time.perf_counter()
            walls.append((b - a) / N * 1e6)
            if len(ticks) > 20:
                d = (np.diff(np.array(ticks, dtype=np.int64)) & 0xffffffff) / TPU
                periods.append(float(np.median(d[5:])))
            if var in ("sock", "rdev"):
                bad += int(np.sum(np.diff(np.array(cnts)) != 1))
        per = f"{np.median(periods):.2f}" if periods else "-"
        return float(np.median(walls[1:])), per, bad

    for var in ("plain", "rdev", "sock", "poll", "plain"):
        w, per, bad = stream(var)
        print(f"RES stream {var:5s}: wall {w:.2f} us/replay, device period {per} us, counter steps != 1: {bad}", flush=True)

    # latency of a single replay on an idle device until the host holds the page
    def single(var, reps=40):
        out = []
        for r in range(reps):
            ttnn.synchronize_device(dev)
            if var == "poll":
                want = counter0() + 1
            a = time.perf_counter()
            ttnn.execute_trace(dev, t1_ if var == "sock" else t0_, cq_id=0, blocking=False)
            if var == "sync":
                ttnn.synchronize_device(dev)
            elif var == "rdev":
                h = ttnn.from_device(st0, blocking=False, cq_id=0)
                ev = ttnn.record_event(dev, 0)
                ttnn.event_synchronize(ev)
                ttnn.to_torch(h)
            elif var == "ev":
                ev = ttnn.record_event(dev, 0)
                ttnn.event_synchronize(ev)
            elif var == "sock":
                sock.read_tensor(page)
            elif var == "poll":
                while int(peek()[0]) - want < 0:
                    pass
            out.append((time.perf_counter() - a) * 1e6)
        return float(np.median(out[2:])), float(np.percentile(out[2:], 90))

    for var in ("sync", "ev", "rdev", "sock", "poll"):
        m, p90 = single(var)
        print(f"RES single {var:5s}: execute_trace -> host has it: median {m:.2f} us (p90 {p90:.2f}); "
              f"minus the kernel spin {m - SPIN / TPU:.2f} us", flush=True)
    print("DONE", flush=True)
except Exception as ex:
    import traceback
    print("ERR", type(ex).__name__, str(ex)[:1500], flush=True)
    print("ERR at:", [f"{f.name}:{f.lineno}" for f in traceback.extract_tb(ex.__traceback__)][-6:], flush=True)
finally:
    ttnn.close_mesh_device(dev)
