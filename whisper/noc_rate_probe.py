"""Probe: what the NIUs and the NoC links of the 10 x 10 grid carry (kernels/noc_rate.cpp).

  cd /tt && python3 /work/noc_rate_probe.py [tests=a,b,...] [reps=3]
Times are wall-clock ticks taken on the cores (1350 ticks = 1 us): from the first write issued by any sender to the
last acknowledgement any sender has seen. Tests:
  uni     one core writes 16 x size bytes to one other core (neighbour below / far end of its column), per NoC
  col     the top core of column 0 multicasts 16 x size bytes to the other 9 of its column, NoC 0 / 1 / alternating
  row     the same along row 0
  chain   the 10 cores of a column send 3 rounds of 18,304-B pieces (a weight group each) one behind the other's tag
          (lead 1), on NoC 1 as the encoder does; on NoC 0; two chains, one per NoC (lead 2, alternating);
          one column alone and all 10 columns at once
  big     the same bytes as fewer, larger pieces (one sender per round)
  xrow    the x gather of the matmul programs: the 10 cores of a row send 40,960 B each to the other 9, chained
"""
import os, sys
import numpy as np
import torch
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S

args = sys.argv[1:]
opt = lambda name, d, cast=str: next((cast(a_[len(name) + 1:]) for a_ in args if a_.startswith(name + "=")), d)
TESTS = opt("tests", "uni,col,row,chain,big,xrow").split(",")
REPS = opt("reps", 3, int)

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600)
U32, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
NXY = 10
r = S.Ring(dev, NXY, NXY, 0, 0)
SRC_B, DST_B, TAG_B, ST_W = 65536, 262144, 16384, 64
ONE_OFF = TAG_B - 16
WORDS = (SRC_B + DST_B + TAG_B) // 4 + ST_W
buf = ttnn.from_torch(torch.zeros(1, r.n, 1, WORDS, dtype=torch.int32), dtype=U32, layout=RM, device=dev, memory_config=r.hs(WORDS, 1))
base = buf.buffer_address()
assert base % 16 == 0, base
SRC, DST, TAGS, ST = base, base + SRC_B, base + SRC_B + DST_B, base + SRC_B + DST_B + TAG_B
noc = {(c.x, c.y): dev.worker_core_from_logical_core(c) for c in r.core_list}
px = sorted({p.x for p in noc.values()})
py = sorted({p.y for p in noc.values()})
print(f"INFO NoC x {px} y {py}", flush=True)
zeros = ttnn.from_torch(torch.zeros(1, r.n, 1, WORDS, dtype=torch.int32), dtype=U32, layout=RM)


def rect(c, kind):
    """(NoC 0 start/end, NoC 1 start/end) of core c's column ('col') or row ('row')."""
    p = noc[(c.x, c.y)]
    if kind == "col":
        return [p.x, py[0], p.x, py[-1]], [p.x, py[-1], p.x, py[0]]
    return [px[0], p.y, px[-1], p.y], [px[-1], p.y, px[0], p.y]


def run(name, senders, nbytes):
    """senders: {(cx, cy): dict(n, size, kind (0 uni / 1 mcast), sel, pos, len, lead, ndst, step, rc0, rc1, delay)}"""
    rt = []
    for c in r.core_list:
        s = senders.get((c.x, c.y))
        if s is None:
            rt.append((c, [0] * 7 + [ST] + [0] * 4 + [TAGS + ONE_OFF] + [0] * 4 + [0] * 8))
        else:
            rt.append((c, [1, s["n"], s["size"], s["kind"], s["sel"], SRC, DST, ST, s.get("pos", 0), s.get("len", 0),
                           s.get("lead", 1), TAGS, TAGS + ONE_OFF, s["ndst"], s.get("step", 0), s.get("delay", 0), s.get("link", 0)]
                       + list(s["rc0"]) + list(s["rc1"])))
    kd = [ttnn.KernelDescriptor(
        kernel_source=f"{HERE}/kernels/noc_rate.cpp", core_ranges=r.cores, compile_time_args=[], named_compile_time_args=[],
        runtime_args=rt, config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                                  noc=ttnn.NOC.RISCV_0_default,
                                                                  noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC))]
    prog = ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[])
    res = []
    for _ in range(REPS):
        ttnn.copy_host_to_device_tensor(zeros, buf)
        ttnn.generic_op([buf, buf], prog)
        ttnn.synchronize_device(dev)
        st = (ttnn.to_torch(buf).to(torch.int64).reshape(r.n, WORDS) & 0xFFFFFFFF)[:, -ST_W:].numpy()
        idx = [i for i, c in enumerate(r.core_list) if (c.x, c.y) in senders]
        assert all(st[i, 15] == 0xC0DE0001 for i in idx), [hex(int(st[i, 15])) for i in idx]
        t1, t2, t3 = st[idx, 1], st[idx, 2], st[idx, 3]
        d = lambda a_, b_: float(((int(a_) - int(b_)) & 0xFFFFFFFF)) / 1350.0
        t0 = min(int(v) for v in t1)
        res.append((max(d(v, t0) for v in t3), max(d(v, t0) for v in t2), float(np.median(st[idx, 4])) / 1350.0))
    tot = min(x[0] for x in res)
    print(f"RES {name:58s} {tot:8.2f} us  {nbytes / 1024 / tot:6.1f} KB/us  (runs: {' '.join(f'{x[0]:.2f}' for x in res)}; "
          f"issued {min(x[1] for x in res):.2f}; tag wait median {res[-1][2]:.2f})", flush=True)
    return tot


SIZES = [64, 1088, 4352, 16384, 18304, 65536]
top = r.core_list[0]
c00 = (0, 0)

if "uni" in TESTS:
    for tgt, label in (((0, 1), "neighbour below"), ((0, 9), "far end of the column"), ((1, 0), "neighbour right"), ((9, 0), "far end of the row")):
        p = noc[tgt]
        for sel in (0, 1):
            for size in SIZES:
                run(f"uni {label}, NoC {sel}, 16 x {size} B", {c00: dict(n=16, size=size, kind=0, sel=sel, ndst=1, rc0=[p.x, p.y, 0, 0], rc1=[p.x, p.y, 0, 0])}, 16 * size)

for kind in ("col", "row"):
    if kind in TESTS:
        r0, r1 = rect(top, kind)
        for sel in (0, 1, 2):
            for size in SIZES:
                run(f"{kind} multicast from core (0,0), NoC {'01A'[sel]}, 16 x {size} B",
                    {c00: dict(n=16, size=size, kind=1, sel=sel, ndst=NXY - 1, rc0=r0, rc1=r1)}, 16 * size)


def chain(cols, size, rounds, sel, lead, per_round=NXY, kind="col", link=0):
    s = {}
    for c in r.core_list:
        along, across = (c.y, c.x) if kind == "col" else (c.x, c.y)
        if across in cols and along < per_round:
            r0, r1 = rect(c, kind)
            s[(c.x, c.y)] = dict(n=rounds, size=size, kind=1, sel=sel, pos=along, len=per_round, lead=lead, ndst=NXY - 1, step=0,
                                 rc0=r0, rc1=r1, link=link)
    return s


if "chain" in TESTS:
    for cols, cl in (([0], "column 0"), (list(range(NXY)), "all 10 columns")):
        for sel, lead, label in ((1, 1, "NoC 1, one chain"), (0, 1, "NoC 0, one chain"), (2, 2, "both NoCs, a chain on each"),
                                 (1, 2, "NoC 1, two pieces in flight"), (2, 1, "alternating NoCs, one chain")):
            run(f"chain {cl}: 3 x 10 pieces of 18304 B, {label}", chain(cols, 18304, 3, sel, lead), 30 * 18304 * len(cols))

if "big" in TESTS:
    for cols, cl in (([0], "column 0"), (list(range(NXY)), "all 10 columns")):
        for per_round, size in ((5, 36608), (2, 91520), (1, 183040)):
            if size > SRC_B:
                # a piece larger than the source buffer: send it as several writes of one sender (n per round)
                continue
            for sel, lead, label in ((1, 1, "NoC 1"), (2, 2, "both NoCs")):
                if lead > per_round:
                    continue
                run(f"big {cl}: 3 x {per_round} pieces of {size} B, {label}", chain(cols, size, 3, sel, lead, per_round),
                    3 * per_round * size * len(cols))

if "xrow" in TESTS:
    for rows, rl in (([0], "row 0"), (list(range(NXY)), "all 10 rows")):
        for sel, lead, label in ((0, 1, "NoC 0, one chain"), (1, 1, "NoC 1, one chain"), (2, 2, "both NoCs, a chain on each"),
                                 (0, 2, "NoC 0, two in flight")):
            run(f"xrow {rl}: 10 pieces of 40960 B, {label}", chain(rows, 40960, 1, sel, lead, kind="row"), 10 * 40960 * len(rows))

if "linkc" in TESTS:
    for link in (0, 1):
        ll = ", linked" if link else ""
        for cols, cl in (([0], "column 0"), (list(range(NXY)), "all 10 columns")):
            run(f"chain {cl}: 3 x 10 pieces of 18304 B, NoC 1{ll}", chain(cols, 18304, 3, 1, 1, link=link), 30 * 18304 * len(cols))
            run(f"chain {cl}: 3 x 10 pieces of 18304 B, both NoCs{ll}", chain(cols, 18304, 3, 2, 2, link=link), 30 * 18304 * len(cols))
        for rows, rl in (([0], "row 0"), (list(range(NXY)), "all 10 rows")):
            run(f"xrow {rl}: 10 pieces of 40960 B, NoC 0{ll}", chain(rows, 40960, 1, 0, 1, kind="row", link=link), 10 * 40960 * len(rows))
            run(f"xrow {rl}: 10 pieces of 40960 B, both NoCs{ll}", chain(rows, 40960, 1, 2, 2, kind="row", link=link), 10 * 40960 * len(rows))

if "link" in TESTS:
    for kind in ("col", "row"):
        r0, r1 = rect(top, kind)
        for sel in (0, 2):
            for size in (64, 4352, 16384, 18304, 40960, 65536):
                for link in (0, 1):
                    run(f"{kind} multicast from core (0,0), NoC {'01A'[sel]}, 16 x {size} B{', linked' if link else ''}",
                        {c00: dict(n=16, size=size, kind=1, sel=sel, ndst=NXY - 1, rc0=r0, rc1=r1, link=link)}, 16 * size)
    for link in (0, 1):
        ll = ", linked" if link else ""
        for cols, cl in (([0], "column 0"), (list(range(NXY)), "all 10 columns")):
            run(f"chain {cl}: 3 x 10 pieces of 18304 B, both NoCs{ll}", chain(cols, 18304, 3, 2, 2, link=link), 30 * 18304 * len(cols))
            run(f"chain {cl}: 3 x 10 pieces of 18304 B, NoC 1{ll}", chain(cols, 18304, 3, 1, 1, link=link), 30 * 18304 * len(cols))
        for rows, rl in (([0], "row 0"), (list(range(NXY)), "all 10 rows")):
            run(f"xrow {rl}: 10 pieces of 40960 B, both NoCs{ll}", chain(rows, 40960, 1, 2, 2, kind="row", link=link), 10 * 40960 * len(rows))
            run(f"xrow {rl}: 10 pieces of 40960 B, NoC 0{ll}", chain(rows, 40960, 1, 0, 1, kind="row", link=link), 10 * 40960 * len(rows))

ttnn.close_device(dev)
