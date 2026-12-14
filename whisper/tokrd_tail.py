"""Probe: wall-clock time from the card producing the end-of-text token to the host (a) seeing it in the loop and
(b) returning from transcribe (drain off: the steps queued past the end are not waited for). Run with TOKRD_TS=1 and
TOK_RD=0 or poll:
  env TOKRD_TS=1 TOK_RD=poll python3 tokrd_tail.py <lang> <clip_dir> <keep.json> [n=40]
The vocabulary program's collector stamps its wall clock into a second ring (vp_io.cpp VP_TOKTS). The host maps the
card's clock to its own after each utterance: 20 single-step replays whose time-stamp records it reads in a tight loop;
the smallest (host time when the record is seen - card time) is the offset, high by at most one 16-byte read (~2 us),
the same way for TOK_RD=0 and poll.
Also prints the host's view of the first token (transcribe's 'features to first token' as the pipeline reports it)."""
import json, os, sys, time
import numpy as np
import soundfile as sf
import ttnn
import sram_whisper as W

lang, cdir, keep = sys.argv[1:4]
n_clips = int(next((a[2:] for a in sys.argv[4:] if a.startswith("n=")), 40))
TPU = 1350.0
counts = {}
c = os.path.join(os.path.dirname(os.path.abspath(keep)), f"counts_{lang}.npy")
if os.path.exists(c):
    counts[lang] = np.load(c)
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192, trace_region_size=200 << 20)
try:
    import enc_variants
    enc_variants.install("fast12")
    w = W.SramWhisper(dev, lang, json.load(open(keep)), {}, lookahead=2, hot_counts=counts)
    assert w.tokring and w.dec.vp.tokts, "run with TOKRD_TS=1"
    w.drain = False
    from feat_fast import FastLogMel
    w.feat_fast = FastLogMel(w.proc.feature_extractor)
    from enc_pipe import EncPipe
    w.enc_pipe = EncPipe(w)
    x, y, ring = w.ring
    seen = {}
    orig_fast = w._fast

    def fast(out, stop, limit=None, pending=None):
        hit = orig_fast(out, stop, limit=limit, pending=pending)
        seen["t"] = time.perf_counter()
        seen["out"] = list(out)
        return hit
    w._fast = fast

    def calib(ref):
        """host time - card time (card ticks relative to ref) in s; smallest over 20 replays, and that read's duration"""
        best = None
        for _ in range(20):
            w._bump()
            w._set(w.pos20, 40); w._set(w.pos1, 40); w._set(w.tok, w.prefix[-1])
            ttnn.synchronize_device(dev)
            ttnn.execute_trace(dev, w.trace, cq_id=0, blocking=False)
            want = ((w.gen << 10) | 40) & 0xFFFFFFFF
            while True:
                a = time.perf_counter()
                q = np.frombuffer(ttnn.cluster.read_from_core(0, x, y, ring + 256 + 8 * 16, 16), dtype=np.uint32)
                b = time.perf_counter()
                if int(q[3]) == want:
                    break
            d = np.int32(np.uint32(int(q[0]) - ref & 0xFFFFFFFF))
            off = b - int(d) / TPU * 1e-6
            if best is None or off < best[0]:
                best = (off, b - a)
        ttnn.synchronize_device(dev)
        return best

    meta = json.load(open(os.path.join(cdir, "meta.json")))
    rd = lambda m: sf.read(os.path.join(cdir, m["file"]), dtype="float32")[0]
    for m in meta[:2]:
        w.transcribe(rd(m), m["file"])
    res = []
    for m in meta[2:2 + n_clips]:
        r = w.transcribe(rd(m), m["file"])
        t_ret = time.perf_counter()
        out = seen["out"]
        if out[-1] != w.eos:
            continue
        p = len(w.prefix) - 1 + len(out) - 1                 # the step at P - 1 + j emits out[j]
        ttnn.synchronize_device(dev)                         # (the steps run past the end are done; the ring slot of p
        q = np.frombuffer(ttnn.cluster.read_from_core(0, x, y, ring + 256 + (p & 15) * 16, 16), dtype=np.uint32)
        if int(q[1]) != p or int(q[2]) != w.gen:             #  is not reused before p + 16, beyond the run-ahead)
            print(f"WARN {m['file']}: no time stamp for position {p} generation {w.gen}: {q.tolist()}", flush=True)
            continue
        off, err = calib(int(q[0]))
        t_dev = off                                          # host time of the card's end-token stamp
        res.append(((seen["t"] - t_dev) * 1e6, (t_ret - t_dev) * 1e6, err * 1e6))
    a = np.array(res)
    print(f"RES TOK_RD={W.TOK_RD} {lang}: {len(a)} clips ending in end of text: card writes the end token -> host has it "
          f"median {np.median(a[:, 0]):.1f} us (p10 {np.percentile(a[:, 0], 10):.1f}, p90 {np.percentile(a[:, 0], 90):.1f}); "
          f"-> transcribe returns median {np.median(a[:, 1]):.1f} us; clock read {np.median(a[:, 2]):.1f} us", flush=True)
finally:
    ttnn.close_mesh_device(dev)
