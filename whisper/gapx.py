"""Launch-gap experiments: per-token device time of traces holding k token steps (the pipeline's step, the same
programs and tensors, queued k times in one trace), queued back to back (median of 6 x n tokens).
  python3 gapx.py <lang> <clip_dir> <keep.json> [k ...]   (env LG_PAD etc. as for fused.py)"""
import json, os, sys, time
import numpy as np
import soundfile as sf
import ttnn
import sram_whisper as W

lang, cdir, keep = sys.argv[1:4]
ks = [int(a) for a in sys.argv[4:]] or [1, 2, 3]
counts = {}
c = os.path.join(os.path.dirname(os.path.abspath(keep)), f"counts_{lang}.npy")
if os.path.exists(c):
    counts[lang] = np.load(c)
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=int(os.environ.get("FE_L1S", "8192")), trace_region_size=200 << 20)
try:
    import enc_variants
    enc_variants.install("fast12")
    w = W.SramWhisper(dev, lang, json.load(open(keep)), {}, lookahead=2, hot_counts=counts)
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
        w._bump()                                  # (TOK_RD=poll: a new generation for the records of these steps)
        w._set(w.pos20, p); w._set(w.pos1, p); w._set(w.tok, w.prefix[-1])
        ttnn.synchronize_device(dev)

    first["hist"] = w.hist                      # the pipeline's vocabulary program (VP_HIST with TRACE_STEPS=2)

    def steps(k):
        for _ in range(k):
            dec.step_merged(w.pos20, first, logits=True)

    res = {}
    for k in ks:
        tid = w.trace if k == 1 else w.trace2 if k == 2 and w.trace2 is not None else cap(lambda k=k: steps(k))
        for rdt in (False, True) + (("poll",) if w.poll else ()):
            ts = []
            n = 48 // k
            for rep in range(7):
                setp(40)
                t0 = time.perf_counter()
                pend = []
                for j in range(n):
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                    if rdt == "poll":                  # the host waits for the tokens of the replay two behind
                        lag = 2 if 3 * k <= 16 else 1  # (the card may be up to (lag + 1) k positions past the
                        if j >= lag:                   #  one read; the record ring holds 16)
                            for s_ in range(k):
                                w._poll(40 + (j - lag) * k + s_)
                    elif rdt:
                        pend.append((ttnn.from_device(w.tok if k == 1 or w.hist is None else w.hist, blocking=False, cq_id=0),
                                     ttnn.record_event(dev, 0)))
                        if len(pend) > 2:
                            h, ev = pend.pop(0)
                            ttnn.event_synchronize(ev)
                ttnn.synchronize_device(dev)
                ts.append((time.perf_counter() - t0) / (n * k) * 1e6)
            res[f"k{k}{'+poll' if rdt == 'poll' else '+rd' if rdt else ''}"] = float(np.median(ts[1:]))
    print(f"RES TRACE_STEPS={os.environ.get('TRACE_STEPS', '')} DL_CFG_PAD={os.environ.get('DL_CFG_PAD', '')} us per token: " + ", ".join(f"{a} {b:.2f}" for a, b in res.items()), flush=True)
finally:
    ttnn.close_mesh_device(dev)
