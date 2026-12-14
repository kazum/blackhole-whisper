"""Premise check for a shortened conv front end: does tt-metal's conv1d give the same bits for the same window when
the total input length is shorter?
  cd /tt && timeout 900 python3 /work/fe_probe.py [lang:file ...]
For every clip: features (FastLogMel), the front end (EncPipe.front_end, same code and settings, a separate set of
prepared weights per length) on all 3000 frames and on the first m frames for several m; raw bfloat16 comparison;
then per-length device time of the front end as a trace."""
import os, sys, json, time, types
import numpy as np
import soundfile as sf
import torch
import ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enc_variants
from feat_fast import FastLogMel
from enc_pipe import EncPipe
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

REPO = "openai/whisper-large-v3-turbo"
clips = sys.argv[1:] or ["en:f0010.wav"]
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=int(os.environ.get('FE_L1S', 65536)), trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    enc_variants.install("fast12")
    proc = WhisperProcessor.from_pretrained(REPO)
    hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval().to(torch.bfloat16)
    cfg = hf.config
    enc = hf.model.encoder
    ff = FastLogMel(proc.feature_extractor)
    mapper = ttnn.ReplicateTensorToMesh(dev)
    P = {}

    def params(m):
        if m not in P:
            ns = types.SimpleNamespace
            P[m] = ns(conv1=ns(weight=enc.conv1.weight.detach().clone(), bias=enc.conv1.bias.detach().clone()),
                      conv2=ns(weight=enc.conv2.weight.detach().clone(), bias=enc.conv2.bias.detach().clone()))
        return P[m]

    def fe_self(m):
        w = types.SimpleNamespace(params=types.SimpleNamespace(encoder=params(m)), mapper=mapper)
        return types.SimpleNamespace(w=w, cfg=cfg, dev=dev)

    def host(feats, m):
        x = feats[:, :, :m].unsqueeze(1).contiguous().to(torch.bfloat16)
        return ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)

    def run(feats, m):
        x = ttnn.to_device(host(feats, m), dev)
        y = EncPipe.front_end(fe_self(m), x)
        out = ttnn.to_torch(y).reshape(-1, cfg.d_model).view(torch.int16).clone()
        print(f"   m={m}: out shape {tuple(y.shape)} padded {tuple(y.padded_shape)} {y.memory_config().memory_layout} {y.memory_config().buffer_type} {y.layout}", flush=True)
        ttnn.deallocate(y); ttnn.deallocate(x)
        return out

    lengths_seen = set()
    for c in clips:
        lang, fn = c.split(":")
        meta = {m["file"]: m for m in json.load(open(f"/work/fleurs_{lang}/meta.json"))}
        audio = sf.read(f"/work/fleurs_{lang}/{fn}", dtype="float32")[0]
        feats = ff(audio)
        n = ff.frames_needed(len(audio))
        fb = feats.to(torch.bfloat16).view(torch.int16)[0]          # [128, 3000]
        same = (fb == fb[:, -1:]).all(0)
        c0 = 3000 - int(torch.flip(same, [0]).int().cumprod(0).sum())  # first frame of the constant tail
        print(f"CLIP {c} dur {meta[fn]['dur_s']} s samples {len(audio)} n {n} constant input from frame {c0}", flush=True)
        if n is None:
            continue
        full = run(feats, 3000)
        # constant region of the full output (rows equal to row 1498)
        eq = (full == full[1498:1499]).all(1)
        j0 = 1499 - int(torch.flip(eq[:1499], [0]).int().cumprod(0).sum())
        print(f"  full: rows {j0}..1498 equal to row 1498; row 1499 == row 1498: {bool(eq[1499])}, "
              f"differing elements in row 1499: {int((full[1499] != full[1498]).sum())}", flush=True)
        ms = sorted({m for m in (n, n + 64, n + 128, 1024, 1088, 1536, 1600, 2048, 2112) if n <= m < 3000})
        for m in ms:
            s = run(feats, m)
            R = m // 2
            d = (s != full[:R]).any(1)
            bad = d.nonzero().flatten().tolist()
            last_vs_1499 = bool((s[R - 1] == full[1499]).all())
            print(f"  m={m} (R={R}): rows differing from full {bad[:8]}{'...' if len(bad) > 8 else ''} ({len(bad)} of {R}); "
                  f"short last row == full row 1499: {last_vs_1499}; row R-2 == full const row 1498: {bool((s[R - 2] == full[1498]).all())}", flush=True)
            if bad and bad[0] < R - 1:
                r = bad[0]
                dd = (s[r] != full[r]).nonzero().flatten()
                print(f"    first bad row {r}: {len(dd)} elements, cols {dd[:10].tolist()}", flush=True)
            lengths_seen.add(m)

    # device time per length: the front end as a trace, executed blocking, median of 40
    audio = sf.read(f"/work/fleurs_en/f0010.wav", dtype="float32")[0]
    feats = ff(audio)
    for m in [3000, 2112, 2048, 1600, 1536, 1088, 1024, 576, 512]:
        x = ttnn.to_device(host(feats, m), dev)
        y = EncPipe.front_end(fe_self(m), x)
        ttnn.deallocate(y)
        ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        y = EncPipe.front_end(fe_self(m), x)
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ts = []
        for _ in range(40):
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append(time.perf_counter() - t0)
        # an empty-ish reference: the same blocking call overhead is in every number
        print(f"TIME m={m}: front end trace median {np.median(ts) * 1e3:.3f} ms (min {min(ts) * 1e3:.3f})", flush=True)
        ttnn.release_trace(dev, tid)
        ttnn.deallocate(y); ttnn.deallocate(x)
finally:
    ttnn.close_mesh_device(dev)
