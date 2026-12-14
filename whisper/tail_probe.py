"""Where the token's tail goes: trace-slope time of the step with the glue operations added one at a time.

  cd /tt && python3 /work/tail_probe.py ja|en
A = 4 layer programs + vocabulary matmul, B = A + row-major copy of the logits, C = B + argmax, D = C + copy of the
index into the token tensor, E = D + position increment (= the pipeline's step). V = the vocabulary matmul alone.
"""
import json, os, sys, time
import numpy as np
import soundfile as sf
import torch
import ttnn
sys.path.insert(0, "/work")
import sram_whisper as W
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

lang = sys.argv[1]
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    import enc_variants
    enc_variants.install("fast8k")
    keep = json.load(open(f"/work/vocab/keep_{lang}_100.json"))
    w = W.SramWhisper(dev, lang, keep, {"vp": 0}, lookahead=2,   # vp=0: this probe times tt-metal's vocabulary path
                        hot_counts={lang: np.load(f"/work/vocab/counts_{lang}.npy")})
    from feat_fast import FastLogMel
    from enc_pipe import EncPipe
    w.feat_fast = FastLogMel(w.proc.feature_extractor, threads=0)
    w.enc_pipe = EncPipe(w)
    meta = json.load(open(f"/work/fleurs_{lang}/meta.json"))
    audio, _ = sf.read(f"/work/fleurs_{lang}/{meta[0]['file']}", dtype="float32")
    for _ in range(2):
        text, ids, t = w.transcribe(audio, meta[0]["file"])
    print(f"INFO {lang}: {text!r} loop {t['loop_ms']:.2f} ms / {t['tokens']} tokens, table {w.dec.n_table} columns", flush=True)
    d = w.dec
    w._set(w.pos20, 20); w._set(w.tok, w.tok2idx[ids[3]])

    def step(upto):
        if upto == "V":
            lg = ttnn.matmul(d.fin["y"], d.cold, program_config=d.tab["cold_pc"], memory_config=ttnn.L1_MEMORY_CONFIG,
                             compute_kernel_config=d.mm_k, dtype=ttnn.bfloat16)
            ttnn.deallocate(lg)
            return
        lg = d.step_merged(w.pos20, dict(tok=w.tok, embed=w.embed, pembed=w.pembed))
        if upto == "A":
            ttnn.deallocate(lg); return
        rm = ttnn.to_layout(ttnn.reshape(lg, (1, 1, d.n_table)), ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if upto == "B":
            ttnn.deallocate(rm); return
        idx = ttnn.argmax(rm, dim=-1)
        if upto == "C":
            ttnn.deallocate(idx); ttnn.deallocate(rm); return
        ttnn.copy(idx, w.tok)
        if upto == "E":
            ttnn.plus_one(w.pos20)
        ttnn.deallocate(idx); ttnn.deallocate(rm)

    def slope(upto, reps=(4, 12), iters=40):
        out = []
        for r in reps:
            w._set(w.pos20, 20); w._set(w.tok, w.tok2idx[ids[3]])
            step(upto); ttnn.synchronize_device(dev)
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(r):
                step(upto)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.synchronize_device(dev)
            ts = []
            for _ in range(iters):
                w._set(w.pos20, 20); w._set(w.tok, w.tok2idx[ids[3]])
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                ts.append(time.perf_counter() - t0)
            ttnn.release_trace(dev, tid)
            out.append(float(np.median(ts)))
        return (out[1] - out[0]) / (reps[1] - reps[0]) * 1e6

    prev = None
    for u in ("V", "A", "B", "C", "D", "E"):
        us = slope(u)
        print(f"RES {lang} {u}: {us:7.1f} us" + (f"  (+{us - prev:.1f})" if prev is not None and u != "A" else ""), flush=True)
        prev = us
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    print(f"ERR {type(e).__name__}: {' | '.join(lines[:6])[:1200]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-5:], flush=True)
ttnn.close_mesh_device(dev)
