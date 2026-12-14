"""Probe: is a write's source still being read out of L1 when noc_async_writes_flushed() returns? (kernels/outg_probe.cpp;
the question behind ENC_WOUT / KV_WOUT, kernels/noc_out.h)

  cd /tt && python3 /work/outg_probe.py [sizes=1088,16384] [modes=2,0,1,3] [geos=pair,gath] [conds=quiet,cong]
         [rounds=1500]

Every sender writes `size` bytes per round from its source to its destination core and then, after the wait of the
mode, poisons the whole source; after the write's acknowledgement it reads the destination back. Modes: 0 = flushed
(the old form), 1 = the outgoing counter of the transaction id (the new form), 2 = no wait (control: the checker sees
poison), 3 = flushed, then the ticks until the outgoing counter is 0 (no poison).
Geometries (10 x 10 grid, every row the same, processor 0 / NoC 0): pair = cores x = 0, 4 write x + 1;
gath = cores x = 1..5 write core x = 0 of their row (five writers into one NIU).
Conditions: quiet; cong = the other cores of the row (pair: x = 2, 3, 6..9; gath: 6..9) stream 8 KB writes into the
row's destinations meanwhile (load on the receivers' NIUs and the row's links).
Per run: RES line: rounds, rounds where the outgoing counter was nonzero right behind the wait, rounds with wrong
words at the destination, wrong words, wait ticks (mean / max), mode 3: gap ticks (mean / max).
"""
import os, sys, time
import torch
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S

args = sys.argv[1:]
opt = lambda name, d, cast=str: next((cast(a_[len(name) + 1:]) for a_ in args if a_.startswith(name + "=")), d)
SIZES = [int(v) for v in opt("sizes", "1088,16384").split(",")]
MODES = [int(v) for v in opt("modes", "2,0,1,3").split(",")]
GEOS = opt("geos", "pair,gath").split(",")
CONDS = opt("conds", "quiet,cong").split(",")
ROUNDS = opt("rounds", 1500, int)

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192)
U32, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
r = S.Ring(dev, 10, 10, 0, 0)
MAXB = 16384
ST, SRC, CHK, SSRC, RCV = 0, 256, 256 + MAXB, 256 + 2 * MAXB, 256 + 2 * MAXB + 8192   # RCV: 9 slots of MAXB
END = RCV + 9 * MAXB + 8192                                                          # + the streamers' target block
WORDS = (END + 64) // 4
buf = ttnn.from_torch(torch.zeros(1, r.n, 1, WORDS, dtype=torch.int32), dtype=U32, layout=RM, device=dev, memory_config=r.hs(WORDS, 1))
A = (buf.buffer_address() + 63) // 64 * 64
AW = (A - buf.buffer_address()) // 4
cores = [(c.x, c.y) for c in r.core_list]
CI = {xy: i for i, xy in enumerate(cores)}
NC = {xy: dev.worker_core_from_logical_core(ttnn.CoreCoord(*xy)) for xy in cores}
NARGS = 12


def build(geo, cond, nb, mode, dur):
    rt, dests = {}, set()
    for y in range(10):
        pairs = [((x, y), (x + 1, y)) for x in (0, 4)] if geo == "pair" else [((x, y), (0, y)) for x in range(1, 6)]
        for k, (s, d) in enumerate(pairs):
            slot = A + RCV + (k if geo == "gath" else 0) * MAXB
            rt[s] = [1, A + ST, ROUNDS, mode, nb, A + SRC, A + CHK, NC[d].x, NC[d].y, slot, (CI[s] * 7919 + 1) & 0xFFFF]
            dests.add(d)
    if cond == "cong":
        idle = [c for c in cores if c not in rt]
        for k, c in enumerate(idle):
            t = (1 + 4 * (k & 1), c[1]) if geo == "pair" else (0, c[1])
            rt[c] = [3, A + ST, NC[t].x, NC[t].y, A + SSRC, A + RCV + 9 * MAXB, dur]
    for c in cores:
        rt.setdefault(c, [0, A + ST])
        rt[c] = rt[c] + [0] * (NARGS - len(rt[c]))
    cfg = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0,
                                            noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
    kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/outg_probe.cpp", core_ranges=r.cores, compile_time_args=[],
                                named_compile_time_args=[], defines=[],
                                runtime_args=[(ttnn.CoreCoord(*c), rt[c]) for c in cores], config=cfg)]
    return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[]), rt


tot = {}
t_start = time.time()
for nb in SIZES:
    for geo in GEOS:
        for cond in CONDS:
            for mode in MODES:
                dur = 1350 * 1000 * (60 if nb > 4096 else 20)
                prog, rt = build(geo, cond, nb, mode, dur)
                t = time.perf_counter()
                ttnn.generic_op([buf, buf], prog)
                ttnn.synchronize_device(dev)
                wall = time.perf_counter() - t
                m = (ttnn.to_torch(buf).to(torch.int64).reshape(r.n, WORDS) & 0xFFFFFFFF)[:, AW:AW + 16].numpy()
                agg = dict(rounds=0, og=0, badr=0, badw=0, wmax=0, wsum=0, gmax=0, gsum=0, err=0, stale_src=0, first=None)
                for c, a_ in rt.items():
                    w = [int(v) for v in m[CI[c]]]
                    if a_[0] == 1:
                        if w[0] != 0xC0DE0001:
                            agg["err"] += 1
                            continue
                        agg["rounds"] += w[1]
                        agg["og"] += w[2]
                        agg["badr"] += w[3]
                        agg["badw"] += w[4]
                        agg["wmax"] = max(agg["wmax"], w[5])
                        agg["wsum"] += w[6]
                        agg["gmax"] = max(agg["gmax"], w[7])
                        agg["gsum"] += w[8]
                        agg["stale_src"] += w[12]
                        if w[9] and agg["first"] is None:
                            agg["first"] = dict(core=c, round=w[9] - 1, word=w[10], value=hex(w[11]))
                    elif a_[0] == 3 and w[0] != 0xC0DE0003:
                        agg["err"] += 1
                n = max(agg["rounds"], 1)
                gap = f" gap mean {agg['gsum'] / n:.0f} max {agg['gmax']}" if mode == 3 else ""
                print(f"RES size {nb:5d} {geo:4s} {cond:5s} mode {mode}: rounds {agg['rounds']} outgoing nonzero behind the wait "
                      f"{agg['og']} | rounds with poison at the destination {agg['badr']} (words {agg['badw']}) | wait ticks mean "
                      f"{agg['wsum'] / n:.0f} max {agg['wmax']}{gap} | err {agg['err']} stale-src {agg['stale_src']} | "
                      f"first {agg['first']} | {wall:.2f} s", flush=True)
                k = (nb, mode)
                a = tot.setdefault(k, [0, 0, 0, 0])
                a[0] += agg["rounds"]; a[1] += agg["og"]; a[2] += agg["badr"]; a[3] += agg["err"]
print(f"TOTAL ({time.time() - t_start:.0f} s)", flush=True)
for (nb, mode), a in sorted(tot.items()):
    print(f"TOT size {nb} mode {mode}: rounds {a[0]} outgoing-nonzero {a[1]} poisoned rounds {a[2]} errors {a[3]}", flush=True)
ttnn.close_device(dev)
