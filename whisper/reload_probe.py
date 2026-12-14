"""Device time of the two parts of the `reload` stage: the arena restore and the cross K/V copies.
  cd /tt && timeout 600 python3 /work/reload_probe.py [ja|en] [iters] [decoder option key=value ...]
After two warm-up utterances: release the arena, sync, restore (sync), copies (sync); medians."""
import json, os, sys, time
import numpy as np
import soundfile as sf
import ttnn
sys.path.insert(0, "/work")
import sram_whisper as SW
import enc_variants
from feat_fast import FastLogMel
from enc_pipe import EncPipe
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

lang = sys.argv[1] if len(sys.argv) > 1 else "ja"
iters = int(sys.argv[2]) if len(sys.argv) > 2 else 40
opts = {k: (int(v) if v.lstrip("-").isdigit() else v) for k, v in (o.split("=") for o in sys.argv[3:])}
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    enc_variants.install(os.environ.get("ENC", "fast12"))
    w = SW.SramWhisper(dev, lang, json.load(open(f"/work/vocab/keep_{lang}_100.json")), opts, lookahead=2)
    w.feat_fast = FastLogMel(w.proc.feature_extractor, threads=0)
    w.enc_pipe = EncPipe(w)
    audio = sf.read(f"/work/fleurs_{lang}/f0000.wav", dtype="float32")[0]
    for _ in range(2):
        text, ids, m = w.transcribe(audio, "f0000.wav", language=lang)
    a = w.dec.arena
    print(f"INFO arena {a.size} B per core, {a.spec.shape}, reload stage {m['reload_ms']:.2f} ms, ids {len(ids)}", flush=True)
    tr, tc = [], []
    views = lambda: [ttnn.to_torch(v) for _, v in w.enc_pipe.staged]
    for _ in range(iters):
        a.release(); ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        a.restore(lang); ttnn.synchronize_device(dev)
        t1 = time.perf_counter()
        w.enc_pipe.copies(); ttnn.synchronize_device(dev)
        t2 = time.perf_counter()
        tr.append(t1 - t0); tc.append(t2 - t1)
    if os.environ.get("ARENA_RD") == "2":        # the restore that reads the keys / values itself, against restore + copies
        import torch
        ref_v, ref_a = views(), ttnn.to_torch(a.t)
        tm = []
        for _ in range(iters):
            a.release(); ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            assert a.restore(lang, fresh=w.enc_pipe.staged)
            ttnn.synchronize_device(dev)
            tm.append(time.perf_counter() - t0)
        got_v, got_a = views(), ttnn.to_torch(a.t)
        print(f"CHECK restore with keys / values: views equal {[bool(torch.equal(x, y)) for x, y in zip(got_v, ref_v)]}, whole arena equal "
              f"{torch.equal(got_a, ref_a)}; median {sorted(tm)[len(tm) // 2] * 1e3:.3f} ms", flush=True)
    if os.environ.get("ARENA_CHECK"):            # the arena right after a restore against its DRAM image, byte by byte
        import torch
        a.release(); ttnn.synchronize_device(dev)
        a.restore(lang); ttnn.synchronize_device(dev)
        got, ref = ttnn.to_torch(a.t), ttnn.to_torch(a.images[lang])
        print(f"CHECK arena after the restore == its image: {torch.equal(got.reshape(-1), ref.reshape(-1))} ({got.numel()} bytes, "
              f"differing {int((got.reshape(-1) != ref.reshape(-1)).sum())})", flush=True)
        w.enc_pipe.copies(); ttnn.synchronize_device(dev)
    for combo in filter(None, os.environ.get("ARENA_SWEEP", "").split(";")):      # "q=4,sh0=5,rot=3;q=64,sh0=4,rot=0"
        for kv in combo.split(","):
            k, v = kv.split("=")
            os.environ["ARENA_" + k.upper()] = v
        a.progs.clear()
        ts = []
        for _ in range(iters + 2):
            a.release(); ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            a.restore(lang, fresh=w.enc_pipe.staged if os.environ.get("ARENA_RD") == "2" else ()); ttnn.synchronize_device(dev)
            ts.append(time.perf_counter() - t0)
        print(f"SWEEP {combo}: restore median {sorted(ts[2:])[len(ts) // 2 - 1] * 1e3:.3f} ms", flush=True)
    if os.environ.get("ARENA_SWEEP"):
        w.enc_pipe.copies(); ttnn.synchronize_device(dev)
    text2, ids2, m2 = w.transcribe(audio, "f0000.wav", language=lang)
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))] * 1e3
    print(f"RELOAD {lang} {opts}: restore median {q(tr, .5):.3f} ms (p10 {q(tr, .1):.3f}, p90 {q(tr, .9):.3f}), "
          f"copies {q(tc, .5):.3f} ms (p10 {q(tc, .1):.3f}, p90 {q(tc, .9):.3f}); ids after the loop {'same' if ids2 == ids else 'DIFFERENT'}", flush=True)
finally:
    ttnn.close_mesh_device(dev)
