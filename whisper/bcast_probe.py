"""Probe: broadcast in a rectangle of cores with NoC multicast + tag words (kernels/bcast_probe.cpp).

  cd /tt && python3 /work/bcast_probe.py [time]
Tests go from the least to the most demanding and stop at the first failure (a kernel that gave up may leave a
transaction in the NoC).
"""
import os, sys, time
import numpy as np
import torch
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600, trace_region_size=64 << 20)
U32, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
ALL = 0xFFFF
NAMES = {0: "multicast+loopback", 1: "unicast", 2: "multicast+local copy"}


def trace_us(fn, reps=(20, 60), iters=25):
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


class Rect:
    def __init__(self, gx, x0, y0, slot):
        self.r = r = S.Ring(dev, gx, 2, x0, y0)
        self.N, self.SLOT, self.W = r.n, slot, slot // 4
        self.noc = [dev.worker_core_from_logical_core(c) for c in r.core_list]
        p = self.noc
        self.box = [min(q.x for q in p), min(q.y for q in p), max(q.x for q in p), max(q.y for q in p)]
        put = lambda n: ttnn.from_torch(torch.zeros(1, r.n, 1, n, dtype=torch.int32), dtype=U32, layout=RM, device=dev,
                                        memory_config=r.hs(n, 1))
        self.GB, self.TAGS, self.OWN = put(self.N * self.W), put(self.N * 4), put(self.W + 16)

    def name(self):
        b = self.box
        return (f"logical x {self.r.core_list[0].x}..{self.r.core_list[-1].x} y {self.r.core_list[0].y}..{self.r.core_list[-1].y} "
                f"= NoC x {b[0]}..{b[2]} y {b[1]}..{b[3]} ({(b[2] - b[0] + 1) * (b[3] - b[1] + 1)} nodes, {self.N} cores)")

    def desc(self, rounds, mode, sender=ALL, limit=200000):
        rt = [(c, [i, self.N, sender] + self.box + [self.GB.buffer_address(), self.TAGS.buffer_address(), self.OWN.buffer_address()]
               + [v for p in self.noc for v in (p.x, p.y)]) for i, c in enumerate(self.r.core_list)]
        kd = [ttnn.KernelDescriptor(
            kernel_source=f"{HERE}/kernels/bcast_probe.cpp", core_ranges=self.r.cores, compile_time_args=[],
            named_compile_time_args=[("rounds", rounds), ("slot", self.SLOT), ("mode", mode), ("limit", limit)], runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default,
                                                     noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC))]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[])

    def run(self, d):
        ttnn.generic_op([self.OWN, self.TAGS, self.GB], d)

    def zero(self, t):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.zeros(tuple(t.shape), dtype=torch.int32), dtype=U32, layout=RM), t)

    def check(self, rounds, mode, sender=ALL):
        """Run once; returns (ok, text)."""
        N, W = self.N, self.W
        self.zero(self.GB); self.zero(self.TAGS); self.zero(self.OWN)
        self.run(self.desc(rounds, mode, sender)); ttnn.synchronize_device(dev)
        g = ttnn.to_torch(self.GB).to(torch.int64).reshape(N, N, W) & 0xFFFFFFFF
        st = (ttnn.to_torch(self.OWN).to(torch.int64).reshape(N, W + 16) & 0xFFFFFFFF)[:, W + 1:W + 7]
        snd = list(range(N)) if sender == ALL else [sender]
        exp = (rounds << 24) | (torch.arange(N).reshape(1, N, 1) << 16) | torch.arange(W).reshape(1, 1, W)
        wrong = (g != exp)[:, snd, :]
        got = [[int(not wrong[c, i].any()) for i in range(len(snd))] for c in range(N)]       # receiver c has sender i's slot
        ok = (not wrong.any()) and bool((st[:, 0] == rounds).all()) and bool((st[:, 2] == 1).all())
        txt = f"{NAMES[mode]}, {'all send' if sender == ALL else f'only core {sender} sends'}, {rounds} round(s): "
        if ok:
            return True, txt + "OK"
        bad_rx = [c for c in range(N) if not all(got[c])]
        txt += (f"FAILED; kernels alive {int((st[:, 5] >> 16 == 0xC0DE).sum())}/{N}; rounds done {st[:, 0].tolist()}; "
                f"receivers with a wrong/missing slot {bad_rx}; ")
        if sender == ALL:
            txt += f"senders missing at receiver 0: {[i for i in range(N) if not got[0][i]]}; "
        txt += (f"write acks flushed {st[:, 2].tolist()}; acks received-expected "
                f"{[int(a - b) for a, b in zip(st[:, 3].tolist(), st[:, 4].tolist())]}")
        return False, txt


try:
    timing = "time" in sys.argv[1:]
    alive = True
    for gx, x0, y0 in ((7, 0, 0), (3, 7, 0), (10, 0, 0), (10, 0, 4)):
        if not alive:
            break
        R = Rect(gx, x0, y0, 128)
        print(f"RES rectangle {R.name()}", flush=True)
        tests = [(1, 1, ALL), (3, 1, ALL), (1, 2, 0), (1, 2, R.N - 1), (1, 0, 0), (1, 0, R.N - 1), (1, 2, ALL), (3, 2, ALL),
                 (50, 2, ALL), (1, 0, ALL), (3, 0, ALL), (50, 0, ALL)]
        good = set()
        for rounds, mode, sender in tests:
            ok, txt = R.check(rounds, mode, sender)
            print(f"RES   {txt}", flush=True)
            if not ok:
                alive = False
                break
            if sender == ALL:
                good.add(mode)
        if alive and timing:
            for mode in sorted(good):
                d1, d9 = R.desc(1, mode), R.desc(41, mode)
                R.zero(R.TAGS)                      # the timing runs repeat round numbers: the check is ">= round"
                t1, t9 = trace_us(lambda: R.run(d1)), trace_us(lambda: R.run(d9))
                print(f"RES   {NAMES[mode]}, slot {R.SLOT} B: launch with 1 round {t1:.2f} us, 41 rounds {t9:.2f} us -> "
                      f"{(t9 - t1) / 40:.3f} us per round", flush=True)
        for t in (R.GB, R.TAGS, R.OWN):
            ttnn.deallocate(t)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    print(f"ERR {type(e).__name__}: {' | '.join(lines[:10])[:1800]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
