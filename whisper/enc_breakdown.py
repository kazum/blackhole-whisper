"""Breakdown of SramWhisper.encode() (features, front end, encoder trace, cross K/V, reload), op by op.
  cd /tt && python3 /work/enc_breakdown.py [--n 40] [--clips /work/fleurs_ja] [--keep /work/vocab/keep_ja_100.json] [--enc fast8]
             [--encode-opt k=v ...]

1) plain: w.encode() as the pipeline runs it, the per-stage medians it reports (feat/enc/kv/reload).
2) per op: every ttnn call made inside encode() is wrapped (device sync before and after, host wall time);
   median per (stage, op, occurrence) over the clips. Sync-separated, so each number = host dispatch + device time
   + one sync round trip (the empty sync is measured and printed; it is NOT subtracted).
"""
import argparse, json, os, sys, time
from collections import defaultdict
import numpy as np
import soundfile as sf
import ttnn
sys.path.insert(0, "/work")
import sram_whisper as SW
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--clips", default="/work/fleurs_ja")
ap.add_argument("--lang", default="ja")
ap.add_argument("--keep", default="/work/vocab/keep_ja_100.json")
ap.add_argument("--enc", default="fast8")
ap.add_argument("--encode-opt", action="append", default=[], help="SramWhisper attribute k=v set before the runs")
ap.add_argument("--no-ops", action="store_true")
ap.add_argument("--new", action="store_true", help="--features fast --enc-mode trace (EncPipe defaults)")
a = ap.parse_args()

NAMES = ["from_torch", "transpose", "conv1d", "gelu", "sharded_to_interleaved", "interleaved_to_sharded", "concat",
         "squeeze", "copy", "execute_trace", "to_memory_config", "linear", "multiply", "pad", "typecast", "reshape",
         "slice", "deallocate", "synchronize_device", "allocate_tensor_on_device", "copy_host_to_device_tensor", "add",
         "experimental.nlp_create_qkv_heads", "to_device", "tilize", "to_layout", "begin_trace_capture"]

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE,
                            trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    import enc_variants
    enc_variants.install(a.enc)
    w = SW.SramWhisper(dev, a.lang, json.load(open(a.keep)), {}, lookahead=2)
    if a.new:
        from enc_pipe import EncPipe
        from feat_fast import FastLogMel
        w.enc_pipe, w.feat_fast = EncPipe(w), FastLogMel(w.proc.feature_extractor)
    for o in a.encode_opt:
        k, v = o.split("=")
        setattr(w, k, int(v) if v.lstrip("-").isdigit() else v)
    meta = json.load(open(os.path.join(a.clips, "meta.json")))[:a.n]
    auds = [sf.read(os.path.join(a.clips, m["file"]), dtype="float32")[0] for m in meta]
    for _ in range(2):
        w.transcribe(auds[0])
    ttnn.synchronize_device(dev)
    # ---- 1) plain
    rows = [w.encode(x) for x in auds]
    rows = [w.encode(x) for x in auds]     # second pass (first may include allocator / cache effects)
    print("PLAIN " + "  ".join(f"{k} {np.median([r[k] for r in rows]):.3f}" for k in rows[0]) + " ms (median of %d)" % len(rows), flush=True)
    t = []
    for _ in range(200):
        t0 = time.perf_counter(); ttnn.synchronize_device(dev); t.append(time.perf_counter() - t0)
    print(f"SYNC empty synchronize_device median {np.median(t)*1e6:.1f} us", flush=True)
    if a.no_ops:
        raise SystemExit
    # ---- 2) per op
    rec = defaultdict(list)
    state = dict(seq=None, depth=0)
    real_sync = ttnn.synchronize_device

    def wrap(name, fn):
        def g(*args, **kw):
            if state["seq"] is None or state["depth"]:
                return fn(*args, **kw)
            real_sync(dev)
            state["depth"] += 1
            t0 = time.perf_counter()
            try:
                out = fn(*args, **kw)
                if name != "synchronize_device":
                    real_sync(dev)
            finally:
                state["depth"] -= 1
            dt = time.perf_counter() - t0
            state["seq"].append((name, dt))
            return out
        return g
    saved = []
    for nm in NAMES:
        mod, attr = (ttnn.experimental, nm.split(".")[1]) if nm.startswith("experimental.") else (ttnn, nm)
        if hasattr(mod, attr):
            saved.append((mod, attr, getattr(mod, attr)))
            setattr(mod, attr, wrap(nm, getattr(mod, attr)))
    gi = ttnn.Tensor.__getitem__
    ttnn.Tensor.__getitem__ = wrap("getitem(slice)", gi)
    # the processor call too
    real_proc = w.proc

    class P:
        def __call__(self, *x, **k):
            if state["seq"] is None:
                return real_proc(*x, **k)
            t0 = time.perf_counter(); out = real_proc(*x, **k); state["seq"].append(("HF processor (host)", time.perf_counter() - t0))
            return out

        def __getattr__(self, n):
            return getattr(real_proc, n)
    w.proc = P()
    real_ff = getattr(w, "feat_fast", None)
    if real_ff is not None:
        def ff(x):
            if state["seq"] is None:
                return real_ff(x)
            t0 = time.perf_counter(); out = real_ff(x); state["seq"].append(("FastLogMel (host)", time.perf_counter() - t0))
            return out
        w.feat_fast = ff
    seqs = []
    for x in auds:
        state["seq"] = []
        t0 = time.perf_counter()
        w.encode(x)
        tot = time.perf_counter() - t0
        seqs.append((state["seq"], tot))
        state["seq"] = None
    for mod, attr, fn in saved:
        setattr(mod, attr, fn)
    ttnn.Tensor.__getitem__ = gi
    w.proc = real_proc
    if real_ff is not None:
        w.feat_fast = real_ff
    # all clips have the same op sequence
    names0 = [n for n, _ in seqs[0][0]]
    assert all([n for n, _ in s] == names0 for s, _ in seqs), "op sequence differs between clips"
    med = [float(np.median([s[i][1] for s, _ in seqs])) * 1e3 for i in range(len(names0))]
    print(f"OPS {len(names0)} wrapped calls, instrumented encode() total median {np.median([t for _, t in seqs])*1e3:.3f} ms, "
          f"sum of op medians {sum(med):.3f} ms", flush=True)
    for i, (n, m) in enumerate(zip(names0, med)):
        print(f"OP {i:3d} {n:36s} {m:8.3f} ms", flush=True)
except SystemExit:
    pass
except Exception as e:  # noqa
    import traceback
    traceback.print_exc()
ttnn.close_mesh_device(dev)
