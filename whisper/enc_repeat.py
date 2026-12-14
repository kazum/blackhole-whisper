"""Does a traced encoder give the same output twice? enc_nll.py found encoder outputs that belong to no clip in 3-5 %
of the executions of the variants that use tt-metal's attention op - in a harness that runs the front end eagerly
between executions of the trace.

  cd /tt && python3 /work/enc_repeat.py [--n 40] [--mode front|idle|alloc] variant ...
Per clip: (front end eagerly ->) input -> trace (run 1) -> trace again on the same input (run 2). With nothing wrong
the two outputs are the same bits.
  front   as enc_nll.py: the front end runs eagerly before run 1
  idle    the input of every clip is prepared before the trace exists (inputs kept in DRAM); 0.5 s of nothing before
          run 1
  alloc   as idle, but tensors are allocated in L1, filled with a pattern and freed before run 1
"""
import argparse, json, os, sys, time
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ap = argparse.ArgumentParser()
ap.add_argument("variants", nargs="+")
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--mode", default="front")
ap.add_argument("--fill", type=float, default=3.0e38)
a = ap.parse_intermixed_args()
REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
cfg = hf.config
meta = json.load(open("/work/fleurs_ja/meta.json"))[:a.n]
feats = []
for m in meta:
    audio, _ = sf.read(f"/work/fleurs_ja/{m['file']}", dtype="float32")
    feats.append(proc(audio, sampling_rate=16000, return_tensors="pt").input_features)

import ttnn
sys.path.insert(0, "/work")
import enc_variants as E
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F
from models.demos.audio.whisper.demo import demo as D

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
rel = lambda x, y: float((x - y).norm() / y.norm().clamp_min(1e-30))
try:
    mapper = ttnn.ReplicateTensorToMesh(dev)
    params, head, kv, cross = D.init_conditional_generation_tt_model(hf.to(torch.bfloat16), cfg, dev, mapper, max_seq_len=32)
    ttnn.deallocate(head)
    for name in a.variants:
        knobs, fr = E.resolve(name)
        E.set_front_end(**fr)
        encoder = E.make_encoder(knobs)
        front = lambda f: F.preprocess_encoder_inputs(cfg, f.unsqueeze(1), parameters=params.encoder, device=dev,
                                                      weights_mesh_mapper=mapper, input_mesh_mapper=mapper)
        emb = front(feats[0])
        spec = (ttnn.Shape(list(emb.shape)), emb.dtype, emb.layout, dev, ttnn.DRAM_MEMORY_CONFIG)
        tin = ttnn.allocate_tensor_on_device(*spec)
        ttnn.copy(emb, tin)
        ttnn.deallocate(emb)
        ins = []
        if a.mode != "front":
            for f in feats:
                e = front(f)
                t = ttnn.allocate_tensor_on_device(*spec)
                ttnn.copy(e, t)
                ttnn.deallocate(e)
                ins.append(t)
        w = encoder(cfg, tin, parameters=params.encoder)
        ttnn.synchronize_device(dev)
        ttnn.deallocate(w, force=True)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        tout = encoder(cfg, tin, parameters=params.encoder)
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        get = lambda: ttnn.to_torch(tout).float().reshape(-1, cfg.d_model)[:1500].clone()
        bad, prev = [], None
        if a.mode == "pad":
            # the 4 rows that pad 1500 frames to 47 tile rows: does their content reach the 1500 real rows of the output?
            vals = [0.0, 1.0, 100.0, 1.0e4, 1.0e10, 3.0e38, float("inf"), float("nan")]
            for j, f in enumerate(feats):
                e = front(f)
                et = ttnn.to_torch(e).float()
                ttnn.deallocate(e)
                outs = []
                for v in vals:
                    hp = ttnn.from_torch(et, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, pad_value=v)
                    ttnn.copy_host_to_device_tensor(hp, tin)
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                    outs.append(get())
                msg = "  ".join(f"{v:g}: {rel(o, outs[0]):.4f}{'' if torch.isfinite(o).all() else ' (non-finite)'}" for v, o in zip(vals[1:], outs[1:]))
                print(f"REP   clip {j}: output (rows 0..1499) vs the one with zero padding rows, padding rows = {msg}", flush=True)
            feats_run = []
        elif a.mode == "check":
            # as enc_nll.py (eager front end, device copy into the trace's input), then the same embedding written from
            # the host with zero padding rows: any difference is the padding rows' doing
            for j, f in enumerate(feats):
                e = front(f)
                ttnn.copy(e, tin)
                et = ttnn.to_torch(e).float()
                ttnn.deallocate(e)
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                o1 = get()
                hp = ttnn.from_torch(et, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, pad_value=0.0)
                ttnn.copy_host_to_device_tensor(hp, tin)
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                o2 = get()
                if not torch.equal(o1, o2):
                    bad.append(j)
                    print(f"REP   clip {j}: output with the front end's padding rows vs with zero padding rows: {rel(o1, o2):.4g} "
                          f"(finite {bool(torch.isfinite(o1).all())})", flush=True)
            feats_run = []
        else:
            feats_run = feats
        for j, f in enumerate(feats_run):
            if a.mode == "front":
                e = front(f)
                ttnn.copy(e, tin)
                ttnn.deallocate(e)
            else:
                ttnn.copy(ins[j], tin)
                ttnn.synchronize_device(dev)
                if a.mode == "alloc":                      # every free L1 block gets the pattern
                    ts = []
                    for kb in (512, 256, 128, 64, 32, 16, 8):
                        while True:
                            try:
                                sp = ttnn.TensorSpec([1, 1, 100 * 32, kb * 1024 // 64 // 32 * 32 if kb >= 64 else 32 * (kb * 1024 // 2048)],
                                                     ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                     ttnn.create_sharded_memory_config([32, 32 * (kb * 1024 // 2048)], ttnn.CoreGrid(y=10, x=10),
                                                                                       ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True))
                                t = ttnn.allocate_tensor_on_device(sp, dev)
                                ttnn.fill(t, a.fill, output_tensor=t) if hasattr(ttnn, "fill") else None
                                ts.append(t)
                            except Exception:
                                break
                    if j == 0:
                        print(f"REP   alloc: {len(ts)} tensors filled with {a.fill}", flush=True)
                    for t in ts:
                        ttnn.deallocate(t)
                else:
                    time.sleep(0.5)
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            o1 = get()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            o2 = get()
            d = rel(o1, o2)
            fin = bool(torch.isfinite(o1).all()), bool(torch.isfinite(o2).all())
            if d != 0 or not all(fin):
                rows = ((o1 - o2).abs().amax(1) > 0).nonzero().flatten()
                dp = rel(o1, prev) if prev is not None else float("nan")
                bad.append(j)
                print(f"REP   clip {j}: run 1 vs run 2 {d:.4f} (finite {fin}); rows that differ {len(rows)} "
                      f"[{int(rows.min()) if len(rows) else -1}..{int(rows.max()) if len(rows) else -1}]; run 1 vs the previous clip's output {dp:.4f}", flush=True)
            prev = o2
        print(f"REP {name} mode {a.mode}: {len(feats)} clips, run 1 differs from run 2 in {len(bad)}: {bad}", flush=True)
        ttnn.release_trace(dev, tid)
        ttnn.deallocate(tin)
        for t in ins:
            ttnn.deallocate(t)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    print(f"ERR {type(e).__name__}: {' | '.join(lines[:4])[:800]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-6:], flush=True)
ttnn.close_mesh_device(dev)
