"""Probe / regression test: when the tag word at the end of ONE NoC write is visible in the receiver's L1, is every
earlier byte of that write visible too? (The assumption of DA_TAGW, fused.py; kernels/tagw_probe.cpp,
kernels/tagw_probe_hammer.cpp.)

  cd /tt && python3 /work/tagw_probe.py [layouts=160,12,140] [modes=1w,2w] [geos=prod,fan1,gath,pairs]
         [nocs=n0,n1,f2] [conds=quiet,cong,hammer,sdelay,rdelay] [offs=0,16,32,48] [scale=1] [sfence=0] [soff=0]
         [out=/work/cer_debug/ord_tagw.jsonl]
  (run it through tools/hang_guard.sh: every wait on the device is bounded, but a NoC fault would still hang)

Layouts (bytes of the write / word index of the tag): 160 = DA_TAGW's slot [tile 0 | 16 | tile 1 | tag + 12], tag at
byte 144; 12 = the [sum x^2, sum x, tag] messages, tag at byte 8; 140 = 128 B of data, 8 B, tag at byte 136;
192 = the variant safe by the documented rule (128 B of data, then four 16-byte units each with a tag word, at bytes
128 / 144 / 160 / 176: the last unit of every one of the NIU's four 16-byte write streams; the receiver waits for all
four).
Modes: 1w = data and tag in one write (the scheme under test); 2w = the bytes before the tag, then the tag word as a
second write on the same NoC and static VC (the control: the scheme before DA_TAGW). Positive controls of the
checker, expected to show violations: xn = the data through the other NoC, then the tag through this one (nothing
orders them); tf = the tag write first, then the data write.
Geometries (10 x 10 grid, logical x, y):
  prod   20 senders (rows 2-3, sender i = slot i) each write all 20 receivers (rows 0-1): the decoder's attention row
         to ring traffic; receiver slots at base + stride * i (stride 160 / 16 / 144)
  fan1   one sender (0, 2) to the 20 receivers of rows 0-1 (one slot each)
  gath   the 20 senders of rows 2-3 to one receiver (0, 0) (20 slots)
  pairs  six pairs at once: row neighbours, column neighbours, two far corners, across a row, across a column
NoCs: n0 / n1 = every write on NoC 0 / NoC 1; f2 = noc_fan.h with FAN_NOCS=2 (odd receivers through NoC 1: as
production; prod and fan1 only).
Conditions: quiet; cong = every idle core streams 8 KB writes into the receivers (alternating NoCs, so both the rows'
and the columns' links and the receivers' NIUs are loaded); hammer = cong plus, on every receiver, its second data
movement processor writing / reading 8 KB through its own L1 on the other NoC; hamonly = that without the streams;
hampt = hammer with every receiver reading at production timing (as dl_io.cpp wait_tags_a: all tags of the round,
clear them, then read the slots; the unpacker reads later still); sdelay / rdelay = sender / receiver
waits a random 0..2000 ticks each round. Streams run for a time calibrated on the quiet run (12x); "cov" is the share
of the test rounds' time they overlapped.
offs: the slot area's address modulo 64 (bytes). Receivers with an even index read a slot's words from word 0 up
(farthest from the tag first), odd ones from the word before the tag down.
scale: multiplies the rounds per run. sfence=1: the sender reads its last staged word back before it issues the write
(da_io.cpp does not; separates a staging race at the sender from an arrival-order effect at the receiver).
soff: the sender's staging buffer address modulo 64 ("match": the same as the slot's).

Per run: RES line (writes = slot writes checked, burst = stale words among those loaded in the same poll right
behind the tag word (the last word of each of the 4 16-byte units before the tag's, and the tag's own unit: the
strictest timing a RISC can reach, a cycle or two after the tag's load), viol = data words before the tag seen stale when the tag was
already set, post = words behind the tag, never = still stale after 2M cycles, late = max cycles from the tag read
until the word was correct, span = max cycles the receiver took to read a slot's words after its tag); REC lines for
the first violations (address, its 16-byte unit and that unit's position modulo 64, the tag's). Totals at the end.
"""
import json, os, sys, time
import torch
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S

args = sys.argv[1:]
opt = lambda name, d, cast=str: next((cast(a_[len(name) + 1:]) for a_ in args if a_.startswith(name + "=")), d)
LAYOUTS = opt("layouts", "160,12,140").split(",")
MODES = opt("modes", "1w,2w").split(",")
GEOS = opt("geos", "prod,fan1,gath,pairs").split(",")
NOCS = opt("nocs", "n0,n1,f2").split(",")
CONDS = opt("conds", "quiet,cong,hammer,sdelay,rdelay").split(",")
OFFS = [int(v) for v in opt("offs", "0,16,32,48").split(",")]
SCALE = opt("scale", 1.0, float)
SFENCE = opt("sfence", 0, int)
SOFF = opt("soff", "0")
OUT = opt("out", "/work/cer_debug/ord_tagw.jsonl")

MODE_ID = {"1w": 0, "2w": 1, "xn": 2, "tf": 3, "at": 4, "atk": 5}
# (added in the NoC ordering audit, 2026-12-13: 12s, 16r, 144, 256, 336, 336t; modes at / atk)
LAY = {"160": dict(nb=160, tagw=36, stride=160), "12": dict(nb=12, tagw=2, stride=16), "140": dict(nb=140, tagw=34, stride=144),
       "192": dict(nb=192, tagw=32, stride=192, ntag=4),
       # 12 B at a 12-byte stride: most slots straddle two 16-byte units (two streams) - not a production layout (the
       # decoder's 12-byte slots are 16 bytes apart and 16-aligned), the case the probe had not covered
       "12s": dict(nb=12, tagw=2, stride=12),
       # the [r, mean, -, valid] word quad of DL_RVALID (dl_compute.cpp remote_r): 16 B, 16-aligned, valid in word 3
       "16r": dict(nb=16, tagw=3, stride=16),
       # message 2 with DA_Q4=0 (dl_io.cpp to_attention(2, 128)): 144 B, the number at byte 128 (12 B behind it)
       "144": dict(nb=144, tagw=32, stride=144),
       # message 1 as one write (192 B of values, then four tagged units): DA_M1
       "256": dict(nb=256, tagw=48, stride=256, ntag=4),
       # the encoder's add + norm exchange, write B (ean_io.cpp / efn2_dm.cpp): 336 B, its tag in the last unit
       "336": dict(nb=336, tagw=80, stride=336),
       # the same with a tag in each of the last four units (the documented-safe form; 384 B)
       "336t": dict(nb=384, tagw=80, stride=384, ntag=4)}
ROUNDS = dict(prod=2500, fan1=15000, gath=6000, pairs=40000)
TO = 50 * 1350 * 1000            # 50 ms: any wait longer than this ends the core's run with an error code
DELAY = 2000

# per-core area (bytes from a 64-aligned base A)
MAXB = max(L["stride"] for L in LAY.values())
ST, REC, ACKW, CNT, ACK, SRC = 0, 64, 576, 608, 640, 1024
SLOTS = SRC + (64 + MAXB + 63) // 64 * 64
HST = SLOTS + 64 + (20 * MAXB + 63) // 64 * 64
SSRC = HST + 64
SDST, HSRC, HDST = SSRC + 8192, SSRC + 16384, SSRC + 24576
END = SSRC + 32768
assert all(L["nb"] <= L["stride"] and L["nb"] <= 384 for L in LAY.values())
REC_N = 16
NARGS = 37                       # runtime arguments per core: 16 + up to 20 coordinates + the counter (modes at / atk)

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192)
U32, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
r = S.Ring(dev, 10, 10, 0, 0)
WORDS = (END + 64) // 4
buf = ttnn.from_torch(torch.zeros(1, r.n, 1, WORDS, dtype=torch.int32), dtype=U32, layout=RM, device=dev, memory_config=r.hs(WORDS, 1))
A = (buf.buffer_address() + 63) // 64 * 64
AW = (A - buf.buffer_address()) // 4
zeros = ttnn.from_torch(torch.zeros(1, r.n, 1, WORDS, dtype=torch.int32), dtype=U32, layout=RM)
cores = [(c.x, c.y) for c in r.core_list]
CI = {xy: i for i, xy in enumerate(cores)}
NC = {xy: dev.worker_core_from_logical_core(ttnn.CoreCoord(*xy)) for xy in cores}
XY = lambda xy: (NC[xy].y << 6) | NC[xy].x
print(f"INFO buffer {buf.buffer_address():#x}, A {A:#x}; NoC x {sorted({p.x for p in NC.values()})} y {sorted({p.y for p in NC.values()})}", flush=True)

ROW = lambda y: [(x, y) for x in range(10)]
PAIRS = [((2, 4), (3, 4), "row neighbours"), ((6, 4), (6, 5), "column neighbours"), ((0, 0), (9, 9), "far corner"),
         ((9, 0), (0, 9), "far corner 2"), ((0, 7), (9, 7), "across a row"), ((4, 0), (4, 9), "across a column")]


def groups(geo):
    """[(senders, receivers)]: every sender writes every receiver of its group; sender i fills slot i."""
    if geo == "prod":
        return [(ROW(2) + ROW(3), ROW(0) + ROW(1))]
    if geo == "fan1":
        return [([(0, 2)], ROW(0) + ROW(1))]
    if geo == "gath":
        return [(ROW(2) + ROW(3), [(0, 0)])]
    return [([s], [d]) for s, d, _ in PAIRS]


def build(geo, lay, mode, noc, cond, off, dur):
    L = LAY[lay]
    soff = off if SOFF == "match" else int(SOFF)
    rounds = max(1, int(ROUNDS[geo] * SCALE))
    rt, used, recv = {}, set(), []
    for senders, receivers in groups(geo):
        for i, s in enumerate(senders):
            used.add(s)
            # source and destination agree modulo 16 (and here modulo 64) when the slot stride is not a multiple of 16
            so = (off + L["stride"] * i) % 64 if L["stride"] % 16 else soff
            rt[s] = [1, rounds, A + ST, A + REC, TO, CI[s] * 7919 + 1, L["nb"], L["tagw"] | L.get("ntag", 1) << 8,
                     MODE_ID[mode], len(receivers), A + SRC + so, A + SLOTS + off + L["stride"] * i, A + ACK, i,
                     DELAY if cond == "sdelay" else 0, SFENCE] + [XY(d) for d in receivers]
            rt[s] = rt[s] + [0] * (36 - len(rt[s])) + [A + CNT]
        for j, d in enumerate(receivers):
            used.add(d)
            recv.append(d)
            rt[d] = [2, rounds, A + ST, A + REC, TO, CI[d] * 104729 + 3, L["nb"], L["tagw"] | L.get("ntag", 1) << 8,
                     len(senders), A + SLOTS + off, L["stride"], A + ACK + 16 * j, A + ACKW,
                     DELAY if cond == "rdelay" else 0, 3 if mode in ("at", "atk") else 2 if cond == "hampt" else j & 1,
                     1 if mode == "1w" else 0] + [XY(s) for s in senders]
            rt[d] = rt[d] + [0] * (36 - len(rt[d])) + [A + CNT]
    if cond in ("cong", "hammer", "hampt"):        # (hamonly: the hammer without the streams)
        k = 0
        for c in cores:
            if c not in used:
                t = recv[k % len(recv)]
                rt[c] = [3, 0, A + ST, A + REC, TO, 0, XY(t), A + SDST, A + SSRC, 8192, dur, k & 1]
                k += 1
    for c in cores:
        rt.setdefault(c, [0, 0, A + ST, A + REC, TO, 0])
        rt[c] = rt[c] + [0] * (NARGS - len(rt[c]))     # one size for all runs (the program cache keeps the first's)
    nidx = 1 if noc == "n1" else 0
    cfg = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                            noc=(ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)[nidx], noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
    kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/tagw_probe.cpp", core_ranges=r.cores, compile_time_args=[],
                                named_compile_time_args=[], defines=[("FAN_NOCS", "2" if noc == "f2" else "1")],
                                runtime_args=[(ttnn.CoreCoord(*c), rt[c]) for c in cores], config=cfg)]
    if cond in ("hammer", "hamonly", "hampt"):
        hc = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*d), ttnn.CoreCoord(*d)) for d in recv})
        kd.append(ttnn.KernelDescriptor(
            kernel_source=f"{HERE}/kernels/tagw_probe_hammer.cpp", core_ranges=hc, compile_time_args=[], named_compile_time_args=[],
            defines=[], runtime_args=[(ttnn.CoreCoord(*d), [A + HSRC, A + HDST, 8192, dur, A + HST]) for d in recv],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1,
                                                     noc=(ttnn.NOC.NOC_1, ttnn.NOC.NOC_0)[nidx], noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)))
    return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[]), rt, recv, rounds


def run(geo, lay, mode, noc, cond, off, dur):
    prog, rt, recv, rounds = build(geo, lay, mode, noc, cond, off, dur)
    ttnn.copy_host_to_device_tensor(zeros, buf)
    t = time.perf_counter()
    ttnn.generic_op([buf, buf], prog)
    ttnn.synchronize_device(dev)
    wall = time.perf_counter() - t
    m = (ttnn.to_torch(buf).to(torch.int64).reshape(r.n, WORDS) & 0xFFFFFFFF)[:, AW:].numpy()
    st = lambda c, w: int(m[CI[c], ST // 4 + w])
    L = LAY[lay]
    res = dict(geo=geo, lay=lay, mode=mode, noc=noc, cond=cond, off=off, rounds=rounds, sfence=SFENCE, soff=SOFF,
               writes=0, burst=0, viol=0, post=0, never=0, late=0, anom=0, span=0, errors=[], recs=[])
    t0, t1 = None, None
    for c, a in rt.items():
        code = st(c, 0)
        role = a[0]
        if role in (1, 2):
            if code != 0xC0DE0001:
                res["errors"].append(f"{c} role {role} code {code:#x} detail g={st(c, 10) >> 8} i={st(c, 10) & 0xFF} rounds {st(c, 1)}")
            s0, s1 = st(c, 8), st(c, 9)
            t0 = s0 if t0 is None or ((s0 - t0) & 0xFFFFFFFF) > 0x80000000 else t0
            t1 = s1 if t1 is None or ((s1 - t1) & 0xFFFFFFFF) < 0x80000000 else t1
        if role == 2:
            res["writes"] += st(c, 2)
            res["viol"] += st(c, 3)
            res["post"] += st(c, 4)
            res["anom"] += st(c, 5)
            res["never"] += st(c, 12)
            res["burst"] += st(c, 15)
            res["late"] = max(res["late"], st(c, 6))
            res["span"] = max(res["span"], st(c, 11))
            slot0 = A + SLOTS + off
            for k in range(st(c, 7)):
                g, sl, w, seen, exp, late, span, it = (int(v) for v in m[CI[c], REC // 4 + 8 * k: REC // 4 + 8 * k + 8])
                addr = slot0 + L["stride"] * sl + 4 * w
                tag = slot0 + L["stride"] * sl + 4 * L["tagw"]
                res["recs"].append(dict(core=c, order=a[14], burst=span >> 28 == 0xB, g=g, slot=sl, word=w, seen=seen, exp=exp, late=late, it=it, span=span,
                                        unit_mod64=addr // 16 % 4 * 16, tag_unit_mod64=tag // 16 % 4 * 16,
                                        seen_gen=(~seen & 0xFFFFFFFF if L["tagw"] // 2 <= w < L["tagw"] else seen) >> 7 & 0x7FFFF))
        elif role == 3:
            if code != 0xC0DE0003:
                res["errors"].append(f"{c} streamer code {code:#x}")
    dt = ((t1 - t0) & 0xFFFFFFFF) / 1350.0
    res["us"] = dt
    res["us_round"] = dt / rounds
    if cond in ("cong", "hammer", "hamonly", "hampt"):
        ends = [st(c, 9) for c, a in rt.items() if a[0] == 3] or [int(m[CI[d], HST // 4 + 2]) for d in recv]
        e = min(ends, key=lambda v: (v - t0) & 0xFFFFFFFF)
        res["cov"] = min(1.0, ((e - t0) & 0xFFFFFFFF) / 1350.0 / max(dt, 1e-9))
        res["stream_writes"] = sum(st(c, 13) for c, a in rt.items() if a[0] == 3)
        if cond in ("hammer", "hamonly", "hampt"):
            hs = [int(m[CI[d], HST // 4 + 1]) for d in recv]
            res["hammer_writes"] = sum(hs)
            if any(int(m[CI[d], HST // 4]) != 0xC0DE0005 for d in recv):
                res["errors"].append("hammer did not finish")
    res["wall_s"] = wall
    return res


QUIET_US = {}
tot = {}
fo = open(OUT, "a")
t_start = time.time()
for lay in LAYOUTS:
    for mode in MODES:
        for geo in GEOS:
            for noc in NOCS:
                if noc == "f2" and (geo not in ("prod", "fan1") or mode in ("xn", "tf", "at", "atk")):
                    continue
                for off in OFFS:
                    for cond in CONDS:
                        key = (geo, lay, mode, noc)
                        dur = min(int(12 * QUIET_US.get(key, 20000) * 1350) + 200 * 1350, 1 << 31)
                        res = run(geo, lay, mode, noc, cond, off, dur)
                        if cond == "quiet":
                            QUIET_US[key] = res["us"]
                        fo.write(json.dumps(res) + "\n")
                        fo.flush()
                        k = (lay, mode, geo, noc, cond)
                        a = tot.setdefault(k, dict(writes=0, burst=0, viol=0, post=0, never=0, late=0, err=0, runs=0))
                        for f in ("writes", "burst", "viol", "post", "never"):
                            a[f] += res[f]
                        a["late"] = max(a["late"], res["late"])
                        a["err"] += len(res["errors"])
                        a["runs"] += 1
                        extra = f" cov {res['cov']:.2f}" if "cov" in res else ""
                        print(f"RES {lay:>4s} {mode} {geo:5s} {noc} {cond:6s} off {off:2d}: writes {res['writes']:8d} burst {res['burst']} viol {res['viol']} "
                              f"post {res['post']} never {res['never']} late {res['late']} anom {res['anom']} span {res['span']} "
                              f"{res['us_round']:.2f} us/round{extra} err {len(res['errors'])}", flush=True)
                        for e in res["errors"][:4]:
                            print(f"ERR {e}", flush=True)
                        for x in res["recs"][:6]:
                            print(f"REC {x}", flush=True)
                        if res["errors"]:
                            print("ERR stopping after a failed run", flush=True)
                            ttnn.close_device(dev)
                            sys.exit(2)
print(f"TOTAL ({time.time() - t_start:.0f} s)", flush=True)
for k, a in sorted(tot.items(), key=lambda kv: str(kv[0])):
    print(f"TOT {k[0]:>4s} {k[1]} {k[2]:5s} {k[3]} {k[4]:6s}: runs {a['runs']} writes {a['writes']} burst {a['burst']} viol {a['viol']} post {a['post']} "
          f"never {a['never']} late {a['late']} err {a['err']}", flush=True)
ttnn.close_device(dev)
