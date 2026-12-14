"""PROMPT_KV_ONLY check: dump the device state that later steps read, for a comparison of a run with the switch on
against one with it off (bit-exactness of the shortened last layer in the prompt trace).

Per clip (after some ordinary transcriptions, so the caches also hold older utterances): encode, run the prompt
trace alone, dump the self-attention K/V caches of the 4 layers; then the first real step (trace_lg) and n more
steps, after each: logits (vp dump), final vector y, token, and the caches again.
  python3 kvcmp_probe.py <lang> <clip_dir> <keep.json> <out.pt> [n_clips] [n_steps]
"""
import json, os, sys
import numpy as np
import soundfile as sf
import torch
import ttnn
import sram_whisper as W
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

lang, cdir, keep, out = sys.argv[1:5]
n_clips = int(sys.argv[5]) if len(sys.argv) > 5 else 4
n_steps = int(sys.argv[6]) if len(sys.argv) > 6 else 6
counts = {}
c = os.path.join(os.path.dirname(os.path.abspath(keep)), f"counts_{lang}.npy")
if os.path.exists(c):
    counts[lang] = np.load(c)
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=int(os.environ.get("FE_L1S", "8192")),   # (as sram_whisper.py with FE_SHORT=1)
                            trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    import enc_variants
    enc_variants.install("fast12")
    w = W.SramWhisper(dev, lang, json.load(open(keep)), {}, lookahead=2, hot_counts=counts)
    w.drain = False
    from feat_fast import FastLogMel
    w.feat_fast = FastLogMel(w.proc.feature_extractor)
    from enc_pipe import EncPipe
    w.enc_pipe = EncPipe(w)
    meta = json.load(open(os.path.join(cdir, "meta.json")))
    rd = lambda m: sf.read(os.path.join(cdir, m["file"]), dtype="float32")[0]
    for m in meta[:2]:                                  # warm-up: programs, traces, caches filled with an utterance
        for _ in range(2):
            w.transcribe(rd(m), m["file"])
    print("INFO prompt kv_only", os.environ.get("PROMPT_KV_ONLY", "1"), flush=True)
    dec = w.dec
    t = lambda x: ttnn.to_torch(x).clone()
    caches = lambda: [(t(l.kcr), t(l.vcr)) for l in dec.layers]
    res = []
    for j, m in enumerate(meta[2:2 + n_clips]):
        audio = rd(m)
        w.transcribe(audio, m["file"])                  # an ordinary utterance before (different cache contents)
        w.encode(audio)
        ttnn.execute_trace(dev, w.ptrace, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        r = dict(file=m["file"], prompt=caches(), steps=[])
        for s in range(n_steps):
            ttnn.execute_trace(dev, w.trace_lg, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            r["steps"].append(dict(logits=t(w.logits), y=t(dec.fin["y"]), tok=t(w.tok), pos=t(w.pos20),
                                   caches=caches() if s in (0, n_steps - 1) else None))
        res.append(r)
        print(f"INFO clip {m['file']}: tokens {[int(x['tok'].reshape(-1)[0]) for x in r['steps']]}", flush=True)
    torch.save(res, out)
    print("RES saved", out, flush=True)
finally:
    ttnn.close_mesh_device(dev)
