"""Shortened front end + fe_fill against the full front end, padded bytes included; device times as traces.
  cd /tt && timeout 900 python3 /work/fe_probe2.py [lang:file ...]"""
import os, sys, json, time, types
import numpy as np
import soundfile as sf
import torch
import ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enc_variants
import fe_short
from feat_fast import FastLogMel
from enc_pipe import EncPipe
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

REPO = "openai/whisper-large-v3-turbo"
clips = sys.argv[1:] or ["en:f0010.wav"]
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=int(os.environ.get("FE_L1S", 65536)),
                            trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    enc_variants.install("fast12")
    proc = WhisperProcessor.from_pretrained(REPO)
    hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval().to(torch.bfloat16)
    cfg, enc = hf.config, hf.model.encoder
    ff = FastLogMel(proc.feature_extractor)
    mapper = ttnn.ReplicateTensorToMesh(dev)
    P, cache = {}, {}
    ns = types.SimpleNamespace

    def fe_self(m):
        if m not in P:
            P[m] = ns(conv1=ns(weight=enc.conv1.weight.detach().clone(), bias=enc.conv1.bias.detach().clone()),
                      conv2=ns(weight=enc.conv2.weight.detach().clone(), bias=enc.conv2.bias.detach().clone()))
        return ns(w=ns(params=ns(encoder=P[m]), mapper=mapper), cfg=cfg, dev=dev)

    def host(feats, m):
        return ttnn.from_torch(feats[:, :, :m].unsqueeze(1).contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16,
                               layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)

    padded = lambda t: t.cpu().to_torch_with_padded_shape().reshape(-1, 1280).view(torch.int16).clone()
    Fbuf = ttnn.allocate_tensor_on_device(ttnn.TensorSpec([1, 1500, 1280], ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG), dev)
    buckets = fe_short.buckets_from_env()
    for c in clips:
        lang, fn = c.split(":")
        audio = sf.read(f"/work/fleurs_{lang}/{fn}", dtype="float32")[0]
        feats = ff(audio)
        n = ff.frames_needed(len(audio))
        x = ttnn.to_device(host(feats, 3000), dev)
        y = EncPipe.front_end(fe_self(3000), x)
        ref = padded(y)
        ttnn.deallocate(y); ttnn.deallocate(x)
        pad = ref[1500:]
        print(f"CLIP {c} n {n}: full output padded rows {ref.shape[0]}; rows 1500.. all zero: {bool((pad == 0).all())}, "
              f"distinct values there {torch.unique(pad).numel()}", flush=True)
        x = ttnn.to_device(host(feats, 3000), dev)
        y = EncPipe.front_end(fe_self(3000), x)
        ref2 = padded(y)
        ttnn.deallocate(y); ttnn.deallocate(x)
        print(f"  full again: identical incl. padding {torch.equal(ref, ref2)}; padding rows checksum {int(pad.long().sum())} / {int(ref2[1500:].long().sum())}", flush=True)
        for r in range(1496, 1504):
            print(f"   row {r}: == row 1498 {bool((ref[r] == ref[1498]).all())}, == row 1499 {bool((ref[r] == ref[1499]).all())}, zeros {int((ref[r] == 0).sum())}, first {ref[r, :4].tolist()}", flush=True)
        for m in sorted({b for b in buckets if n is not None and b >= n} | ({n} if n else set())):
            # garbage in F first, so that nothing stale can pass
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1, 1500, 1280), 7.0, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                                            layout=ttnn.TILE_LAYOUT), Fbuf)
            x = ttnn.to_device(host(feats, m), dev)
            S = EncPipe.front_end(fe_self(m), x)
            fe_short.fill(dev, S, Fbuf, cache)
            got = padded(Fbuf)
            d = (got != ref).any(1).nonzero().flatten().tolist()
            print(f"  m={m}: rows differing (of {got.shape[0]} padded) {d[:10]}{'...' if len(d) > 10 else ''} ({len(d)})", flush=True)
            ttnn.deallocate(S); ttnn.deallocate(x)

    # timing as traces: front end (m) alone, fill alone, front end + fill
    audio = sf.read(f"/work/fleurs_en/f0010.wav", dtype="float32")[0]
    feats = ff(audio)
    ttnn.synchronize_device(dev)

    def timed(fn, reps=40):
        fn(); ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        fn()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append(time.perf_counter() - t0)
        ttnn.release_trace(dev, tid)
        return np.median(ts) * 1e3

    hold = []
    def front(m, do_fill):
        def f():
            x = xs[m]
            S = EncPipe.front_end(fe_self(m), x)
            if do_fill:
                fe_short.fill(dev, S, Fbuf, cache)
            hold.append(S)
            if len(hold) > 1:
                ttnn.deallocate(hold.pop(0))
        return f
    xs = {m: ttnn.to_device(host(feats, m), dev) for m in [3000] + buckets}
    Sx = EncPipe.front_end(fe_self(buckets[0]), xs[buckets[0]])
    t_empty = timed(lambda: None)
    print(f"TIME empty trace {t_empty:.3f} ms", flush=True)
    for m in [3000] + buckets:
        t_fe = timed(front(m, False))
        if m != 3000:
            t_both = timed(front(m, True))
            print(f"TIME m={m}: front end {t_fe:.3f} ms, front end + fill {t_both:.3f} ms", flush=True)
        else:
            t_copy = timed(lambda: ttnn.copy(hold[-1], Fbuf))
            print(f"TIME m=3000: front end {t_fe:.3f} ms; copy of its output into F {t_copy:.3f} ms", flush=True)
    S0 = EncPipe.front_end(fe_self(1024), xs[1024]) if 1024 in xs else Sx
    print(f"TIME fill alone (R={S0.shape[-2]}): {timed(lambda: fe_short.fill(dev, S0, Fbuf, cache)):.3f} ms", flush=True)
finally:
    ttnn.close_mesh_device(dev)
