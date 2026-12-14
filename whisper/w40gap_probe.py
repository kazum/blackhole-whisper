"""DL_W40 probe: device time per token step of the pipeline's decoder (vp=1) in its own configuration, by parts.

Builds the pipeline object as kvcmp_probe.py does, transcribes two clips (programs, traces), then times traces that
are queued back to back (no host waits in between; the median of reps):
  step   the pipeline's token step (w.trace: 4 layer programs + the vocabulary program)
  loop   the same with what the greedy loop adds per step: an asynchronous token read + an event
  layers the 4 layer programs alone (logits=False)
  l<k>   the first k layer programs
  vp     the vocabulary program alone
  python3 w40gap_probe.py <lang> <clip_dir> <keep.json> [n_steps]
"""
import json, os, sys, time
import numpy as np
import soundfile as sf
import ttnn
import sram_whisper as W
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

lang, cdir, keep = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 40
counts = {}
c = os.path.join(os.path.dirname(os.path.abspath(keep)), f"counts_{lang}.npy")
if os.path.exists(c):
    counts[lang] = np.load(c)
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=int(os.environ.get("FE_L1S", "8192")),
                            trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    import enc_variants
    enc_variants.install("fast12")
    dbg = os.environ.get("PROBE_DBG") == "1"
    w = W.SramWhisper(dev, lang, json.load(open(keep)), dict(dl_debug=1) if dbg else {}, lookahead=2, hot_counts=counts)
    w.drain = True
    from feat_fast import FastLogMel
    w.feat_fast = FastLogMel(w.proc.feature_extractor)
    from enc_pipe import EncPipe
    w.enc_pipe = EncPipe(w)
    meta = json.load(open(os.path.join(cdir, "meta.json")))
    rd = lambda m: sf.read(os.path.join(cdir, m["file"]), dtype="float32")[0]
    for m in meta[:2]:
        for _ in range(2):
            w.transcribe(rd(m), m["file"])
    ttnn.synchronize_device(dev)
    dec = w.dec
    first = dict(tok=w.tok, embed=w.embed, pembed=w.pembed)

    def cap(fn):
        fn(); ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        fn()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.synchronize_device(dev)
        return tid

    def setp(p):
        w._set(w.pos20, p); w._set(w.pos1, p); w._set(w.tok, w.prefix[-1])
        ttnn.synchronize_device(dev)

    traces = dict(step=w.trace, layers=cap(lambda: dec.step_merged(w.pos20, first, logits=False)),
                  vp=cap(lambda: dec.vp.run(dec.tab["vp"], w.tok, w.pos20, logits=False)))
    for k in (1, 2, 3):
        traces[f"l{k}"] = cap(lambda k=k: dec.step_merged(w.pos20, first, upto=k))

    def run(name, rd_tok=False):
        ts = []
        for rep in range(7):
            setp(40)
            t0 = time.perf_counter()
            pend = []
            for j in range(n):
                ttnn.execute_trace(dev, traces[name], cq_id=0, blocking=False)
                if rd_tok:
                    pend.append((ttnn.from_device(w.tok, blocking=False, cq_id=0), ttnn.record_event(dev, 0)))
                    if len(pend) > 2:
                        h, ev = pend.pop(0)
                        ttnn.event_synchronize(ev)
            ttnn.synchronize_device(dev)
            ts.append((time.perf_counter() - t0) / n * 1e6)
        return float(np.median(ts[1:]))

    res = {k: run(k) for k in ("step", "layers", "l1", "l2", "l3", "vp")}
    res["loop"] = run("step", rd_tok=True)
    print("RES DL_W40=%s us per step (n=%d queued back to back, median of 6): " % (os.environ.get("DL_W40", ""), n)
          + ", ".join(f"{k} {v:.1f}" for k, v in res.items()), flush=True)
    if dbg:
        # per-stage ticks of every layer after one pipeline step (as dl_test.py dl_debug=1)
        import torch
        import fused as FU
        setp(40)
        ttnn.execute_trace(dev, w.trace, cq_id=0, blocking=True)
        names = ["embed", "gather", "ln+qkv", "self attn", "out+send", "gather", "ln+cq", "cross attn", "out+send", "gather",
                 "ln+fc1+gelu+send", "gather h", "fc2", "to next/final"]
        t0s = []
        for li, l in enumerate(dec.layers):
            wd = ttnn.to_torch(l.sc).to(torch.int64).reshape(20, -1)[:, FU.DL["dbg"] // 4 + 16:FU.DL["dbg"] // 4 + 16 + 15] & 0xFFFFFFFF
            d = ((wd[:, 1:] - wd[:, :-1]) & 0xFFFFFFFF).float()
            t0s.append((int(wd[:, 0].min()), int(wd[:, -1].max())))
            print(f"RES layer {li} ticks (total {float(d.sum(1).mean()):.0f}): " + ", ".join(f"{a} {float(v):.0f}" for a, v in zip(names, d.mean(0))), flush=True)
        print("RES ring start/end (min start, max end) per layer, ticks after layer 0's start; gap = next start - end: "
              + "; ".join(f"L{i} {a - t0s[0][0]}..{b - t0s[0][0]}" + (f" gap {t0s[i + 1][0] - b}" if i + 1 < len(t0s) else "")
                          for i, (a, b) in enumerate(t0s)), flush=True)
finally:
    ttnn.close_mesh_device(dev)
