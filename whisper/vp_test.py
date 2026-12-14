"""The vocabulary program alone (vocab_prog.py): correctness against float64 on the stored operands, and time.

  cd /tt && python3 /work/vp_test.py [n=9317] [tail=2] [a=<tile columns per spare-column core>] [fid=hifi2|hifi3|hifi4]
                                     [steps=20] [debug=1] [rd=cols|rows|mix|0|1] [lang=ja|en (the real table)]
tail: tile columns resident on each of the other 100 cores (the arena is made tail x 43,520 B bigger).
ta= / sa= / tr= (VP_ROLE layouts, vocab_prog.table): resident / streamed tile columns per attention core (rows 8-9),
resident tile columns per layer-ring core (rows 0-7, from the arena's end - tr x 43,520 B; the arena keeps its size).
debug=1: logits and ticks are read back (slower program); debug=0: only the token is checked, and the time is right.
"""
import json, sys, time
import numpy as np
import torch
import ttnn
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sram_decoder as S
from vocab_prog import VocabProg, tail_bytes
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

o = dict(n="9317", a="", tail="2", fid="hifi2", steps="20", debug="1", rd="rows6", lang="", seed="0", arena="1300480",
         ta="", sa="", tr="", dump="")
o.update(a.split("=", 1) for a in sys.argv[1:])
fid = dict(lofi=ttnn.MathFidelity.LoFi, hifi2=ttnn.MathFidelity.HiFi2, hifi3=ttnn.MathFidelity.HiFi3, hifi4=ttnn.MathFidelity.HiFi4)[o["fid"]]
torch.manual_seed(int(o["seed"]))
if o["lang"]:
    from transformers import WhisperForConditionalGeneration
    sd = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo").state_dict()
    keep = json.load(open(f"/work/vocab/keep_{o['lang']}_100.json"))
    e = sd["proj_out.weight"].float()[keep].T.contiguous()
    n = e.shape[1]
else:
    n = int(o["n"])
    e = torch.randn(1280, n) * 0.02
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    tail = int(o["tail"])
    arena = S.Arena(dev, int(o["arena"]) + tail_bytes(tail), x1=10)
    dram = lambda shape, dt: ttnn.from_torch(torch.zeros(shape, dtype=torch.int32), dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT).to(dev, ttnn.DRAM_MEMORY_CONFIG)
    tok, pos = dram((1, 1), ttnn.uint32), dram((S.H,), ttnn.int32)
    debug = o["debug"] == "1"
    vp = VocabProg(dev, arena, tail=tail, fidelity=fid, debug=True, rd_noc=o["rd"])
    vp.debug, vp.keep_w = debug, True
    print(f"INFO DRAM banks {vp.banks}", flush=True)
    t0 = time.perf_counter()
    tab = vp.table(e, int(o["a"]) if o["a"] else None, ta=int(o["ta"]) if o["ta"] else None, sa=int(o["sa"]) if o["sa"] else None,
                   tr=int(o["tr"]) if o["tr"] else None)
    ttnn.synchronize_device(dev)
    ns = [p[2] for p in tab["plan"]]
    print(f"INFO table {n} columns = {-(-n // 32)} tile columns: {tab['a']} resident on each of {vp.col.n} spare-column cores "
          f"(capacity {vp.cap}), {tail} on each of {vp.grid.n} others, {sum(ns)} streamed by {len(ns)} cores "
          f"(layer-ring cores: {tab['tr']} resident, attention cores: {tab['ta']} resident; {min(ns, default=0)}-{max(ns, default=0)} each, pieces of {tab['kp']} inner tiles, {sum(ns) * 40 * 1088 / 1e6:.2f} MB), "
          f"laid out in {(time.perf_counter() - t0) * 1e3:.0f} ms", flush=True)
    w8 = vp.stored(tab)[:, :n]
    bad = worst = 0
    dumped = []
    errs, margins = [], []
    for s in range(int(o["steps"])):
        y = vp.set_y(torch.randn(1280) * 2.0)
        host = lambda v, t: ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full(tuple(t.shape), v, dtype=torch.int32), dtype=t.dtype, layout=ttnn.ROW_MAJOR_LAYOUT), t)
        host(12345, tok); host(s, pos)
        vp.run(tab, tok, pos, logits=s % 2 == 1)                      # odd steps: the variant that also leaves the logits in DRAM
        ttnn.synchronize_device(dev)
        got = int(ttnn.to_torch(tok).reshape(-1)[0])
        p = ttnn.to_torch(pos).reshape(-1)
        ref = y.double() @ w8
        top = torch.topk(ref, 2)
        ok = got == int(top.indices[0]) and bool((p == s + 1).all())
        margins.append(float(top.values[0] - top.values[1]))
        line = f"step {s}: token {got} (float64 on the stored operands: {int(top.indices[0])}, margin {margins[-1]:.4f}) pos {p[0]}..{p[-1]}"
        if debug:
            lg, ticks = vp.debug_read(tab)
            lg = lg[:n]
            if s % 2 == 1:
                lgd = ttnn.to_torch(tab["lg"]).float().reshape(-1)[:n]
                dumped.append(lgd.clone())
                assert torch.equal(lgd, lg), f"logits in DRAM differ from the cores' at {int((lgd != lg).sum())} columns"
            err = (lg.double() - ref).abs()
            errs.append(float(err.max()))
            line += f"; logits max err {err.max():.5f} rel {err.norm() / ref.norm():.5f}, argmax of the card's logits {int(lg.argmax())}"
            ok = ok or (got == int(lg.argmax()) and float(ref[int(top.indices[0])] - ref[got]) < 4 * float(err.max()))
        bad += not ok
        if not ok or s < 3:
            print(("OK   " if ok else "BAD  ") + line, flush=True)
    if o["dump"]:
        torch.save(dumped, o["dump"])
    print(f"RES {o['fid']} a {tab['a']} tail {tail}: {int(o['steps']) - bad}/{o['steps']} steps right" +
          (f", logits max err {max(errs):.5f} (smallest winning margin {min(margins):.4f})" if errs else ""), flush=True)
    if debug:
        t = (ticks & 0xFFFFFFFF).astype(np.int64)
        d = lambda a, b: ((t[:, a] - t[:, b]) & 0xFFFFFFFF) / 1350.0
        nc = vp.col.n
        print(f"TICKS (us from the core's start) y here: median {np.median(d(1, 0)):.1f} max {d(1, 0).max():.1f}; scanned: resident cores "
              f"{np.median(d(2, 0)[:nc]):.1f} / {d(2, 0)[:nc].max():.1f}, streaming cores "
              f"{(np.median(d(2, 0)[nc:]) if len(t) > nc else 0):.1f} / {(d(2, 0)[nc:].max() if len(t) > nc else 0):.1f}; "
              f"collector: all records {d(3, 0)[0]:.1f}, done {d(4, 0)[0]:.1f}", flush=True)
        print("TICKS resident cores, y here:", " ".join(f"{v:.1f}" for v in d(1, 0)[:nc]), "| scanned:", " ".join(f"{v:.1f}" for v in d(2, 0)[:nc]), flush=True)
        if len(t) > nc:
            q = lambda v: " / ".join(f"{np.percentile(v, x):.1f}" for x in (10, 50, 90, 100))
            print(f"TICKS streaming cores (p10 / p50 / p90 / max): y here {q(d(1, 0)[nc:])}; first piece {q(d(9, 8)[nc:])}; "
                  f"all pieces {q(d(10, 8)[nc:])}; scanned {q(d(2, 0)[nc:])}", flush=True)
        if tab["plan"] and len(t) == nc + vp.grid.n:
            m = d(10, 8)[nc:].reshape(vp.grid.gy, vp.grid.gx)
            print("MAP all pieces read (us), rows = core y 0..9, columns = core x 0..9:", flush=True)
            for row in m:
                print("MAP " + " ".join(f"{v:5.1f}" for v in row), flush=True)
            m = d(2, 0)[nc:].reshape(vp.grid.gy, vp.grid.gx)
            print("MAPS scanned (us from the core's start), rows = core y 0..9, columns = x 0..9; spare column (x = 10) last:", flush=True)
            for yy, row in enumerate(m):
                print("MAPS " + " ".join(f"{v:5.1f}" for v in row) + f" | {d(2, 0)[yy]:5.1f}", flush=True)
        if len(t) > nc:
            print(f"TICKS reader: first piece {np.median(d(9, 8)[nc:]):.1f} / {d(9, 8)[nc:].max():.1f}, all pieces "
                  f"{np.median(d(10, 8)[nc:]):.1f} / {d(10, 8)[nc:].max():.1f}", flush=True)
    for lgv in (False, True):
        res = []
        for reps in (2, 10):
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(reps):
                vp.run(tab, tok, pos, logits=lgv)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.synchronize_device(dev)
            ts = []
            for _ in range(40):
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                ts.append(time.perf_counter() - t0)
            ttnn.release_trace(dev, tid)
            res.append(float(np.median(ts)))
        print(f"TIME {o['fid']} a {tab['a']} tail {tail} rd {o['rd']} debug {o['debug']}{' +logits' if lgv else ''}: "
              f"{(res[1] - res[0]) / 8 * 1e6:.1f} us per launch", flush=True)
except Exception as ex:  # noqa
    import traceback
    lines = [l.strip() for l in str(ex).splitlines() if l.strip()]
    print(f"ERR {type(ex).__name__}: {' | '.join(lines[:8])[:2500]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(ex.__traceback__)][-6:], flush=True)
ttnn.close_mesh_device(dev)
