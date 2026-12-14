"""Encoder speed + accuracy for enc_variants variants.
  cd /tt && python3 /work/enc_speed.py [--clips /work/fleurs_ja] [--n 2] [--iters 30] [--profile] [--frames N] variant ...

per variant:
  front end      conv stem (tt-metal preprocess_encoder_inputs), eager, device sync, median over 10 runs
  encoder trace  the encoder (variant) captured as ONE trace the way run_encoder_traced_or_eager does it
                 (input copied into a DRAM tensor first); median over --iters execute_trace(blocking=True)
  accuracy       encoder output vs PyTorch float32 on --n clips: |dev - ref| / |ref| and mean frame PCC (every 25th
                 frame) as in enc_probe.py, computed on the trace output; the same error after the decoder's
                 cross-attention key / value projections (what the decoder reads; mean over its layers);
                 per-layer error (layers 0/7/15/23/30) from an eager run with taps
  --profile      per-op time of ONE layer (layer 16): every op of the layer is captured alone in a trace that runs the
                 op 10 times back to back; the trace is executed 7 times (blocking) and the median / 10 is reported.
                 Also: the whole layer as one trace (median of 15), to compare with the sum.
  --frames N     (input-changing experiment) run the encoder on the first N frames only (positions 0..N-1)
"""
import argparse, json, os, sys, time
import numpy as np
import soundfile as sf
import torch
import ttnn
from transformers import WhisperForConditionalGeneration, WhisperProcessor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # (modules next to this file)
import enc_variants as E
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F
from models.demos.audio.whisper.demo import demo as D

ap = argparse.ArgumentParser()
ap.add_argument("variants", nargs="+")
ap.add_argument("--clips", default="/work/fleurs_ja")
ap.add_argument("--n", type=int, default=2)
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--profile", action="store_true")
ap.add_argument("--player", type=int, default=16)
ap.add_argument("--frames", type=int, default=0)
ap.add_argument("--no-acc", action="store_true")
ap.add_argument("--no-layers", action="store_true", help="skip the per-layer (eager, taps) error")
a = ap.parse_intermixed_args()

REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
cfg = hf.config
meta = json.load(open(os.path.join(a.clips, "meta.json")))[:a.n]
feats, ref_layers, ref_out = [], [], []
enc = hf.model.encoder
NF = a.frames or 1500
with torch.no_grad():
    for m in meta:
        audio, _ = sf.read(os.path.join(a.clips, m["file"]), dtype="float32")
        f = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
        feats.append(f)
        if a.frames:   # reference on the truncated input: same front end, first N frames, positions 0..N-1
            x = torch.nn.functional.gelu(enc.conv2(torch.nn.functional.gelu(enc.conv1(f)))).permute(0, 2, 1)[:, :NF]
            x = x + enc.embed_positions.weight[:NF]
            hs = []
            for L in enc.layers:
                o = L(x, None)
                x = o[0] if isinstance(o, tuple) else o
                hs.append(x[0])
            ref_layers.append(hs)
            ref_out.append(enc.layer_norm(x)[0])
        else:
            o = enc(f, output_hidden_states=True)
            ref_layers.append([h[0] for h in o.hidden_states[1:]])
            ref_out.append(o.last_hidden_state[0])
# the decoder's cross-attention projections of the encoder output (k, v per decoder layer), float32
XKV = [w.detach().float().clone() for L in hf.model.decoder.layers for w in (L.encoder_attn.k_proj.weight, L.encoder_attn.v_proj.weight)]
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
rel = lambda x, y: float((x - y).norm() / y.norm())
sync = lambda: ttnn.synchronize_device(dev)


def front(i):
    emb = F.preprocess_encoder_inputs(cfg, feats[i].unsqueeze(1), parameters=params.encoder, device=dev,
                                      weights_mesh_mapper=mapper, input_mesh_mapper=mapper)
    if a.frames:
        emb = ttnn.slice(emb, [0, 0, 0], [1, NF, cfg.d_model])
    return emb


def time_trace(fn, n, reps=1):
    """capture fn() in a trace; returns (median ms per execution / reps, output of the capture)"""
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    out = fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append(time.perf_counter() - t0)
    return tid, float(np.median(ts)) * 1e3 / reps, out


class Profiler:
    """E.HOOK for one layer: every op is first run once (compile + its real output), then captured 10x in a trace."""
    K, N = 10, 7

    def __init__(self):
        self.rows = []

    def __call__(self, name, fn):
        free = lambda o: [ttnn.deallocate(t) for t in (o if isinstance(o, (tuple, list)) else [o])]
        free(fn())                 # compile; the real output only after the trace (the Q/K/V arenas fill L1: no room for two)
        sync()

        def body():
            for _ in range(self.K):
                free(fn())
        tid, ms, _ = time_trace(body, self.N, self.K)
        ttnn.release_trace(dev, tid)
        self.rows.append((name, ms))
        out = fn()
        sync()
        return out


try:
    mapper = ttnn.ReplicateTensorToMesh(dev)
    params, head, kv, cross = D.init_conditional_generation_tt_model(hf.to(torch.bfloat16), cfg, dev, mapper, max_seq_len=32)
    ttnn.deallocate(head)
    if a.frames:
        pe = params.encoder.embed_positions.weight
        params.encoder.embed_positions.weight = ttnn.slice(pe, [0, 0], [NF, cfg.d_model])
    for name in a.variants:
        knobs, fr = E.resolve(name)
        E.set_front_end(**fr)
        encoder = E.make_encoder(knobs)
        # ---- front end time
        emb = front(0); sync()
        ft = []
        for _ in range(10):
            t0 = time.perf_counter(); e2 = front(0); sync(); ft.append(time.perf_counter() - t0); ttnn.deallocate(e2)
        # ---- encoder trace (as run_encoder_traced_or_eager)
        tin = ttnn.allocate_tensor_on_device(ttnn.Shape(list(emb.shape)), emb.dtype, emb.layout, dev, ttnn.DRAM_MEMORY_CONFIG)
        E.put_embedding(emb, tin)
        w = encoder(cfg, tin, parameters=params.encoder); sync(); ttnn.deallocate(w, force=True)
        tid, ems, tout = time_trace(lambda: encoder(cfg, tin, parameters=params.encoder), a.iters)
        msg = f"RES {name:14s} front end {np.median(ft)*1e3:6.2f} ms  encoder trace {ems:7.3f} ms"
        # ---- accuracy from the trace output
        if not a.no_acc:
            rows = []
            for i in range(a.n):
                e = front(i); E.put_embedding(e, tin); ttnn.deallocate(e)
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                out = ttnn.to_torch(tout).float().reshape(-1, cfg.d_model)[:NF]
                pcc = float(np.mean([np.corrcoef(out[t].numpy(), ref_out[i][t].numpy())[0, 1] for t in range(0, NF, 25)]))
                # what the decoder reads of it: the cross-attention keys and values of its layers
                kv = [rel(out @ w.T, ref_out[i] @ w.T) for w in XKV]
                rows.append([rel(out, ref_out[i]), pcc, float(np.mean(kv[0::2])), float(np.mean(kv[1::2]))])
            r = np.array(rows)
            msg += (f"  output err {r[:,0].mean()*100:5.2f}% (per clip {' '.join(f'{x*100:.2f}' for x in r[:,0])})  frame pcc {r[:,1].mean():.5f}"
                    f"  cross-attention keys {r[:,2].mean()*100:5.2f}% values {r[:,3].mean()*100:5.2f}%")
        ttnn.release_trace(dev, tid)
        print(msg, flush=True)
        if not a.no_acc and not a.no_layers:
            lay, lay_c, lay_dc = [], [], []
            for i in range(a.n):
                taps = []
                e = front(i)
                ttnn.deallocate(E.make_encoder(knobs, taps)(cfg, e, parameters=params.encoder))
                lay.append([rel(taps[j][:NF], ref_layers[i][j]) for j in (0, 7, 15, 23, 30)])
                # the same without the frames' means (a layer norm does not see them), and the size of the mean
                ctr = lambda t: t - t.mean(1, keepdim=True)
                lay_c.append([rel(ctr(taps[j][:NF]), ctr(ref_layers[i][j])) for j in (0, 7, 15, 23, 30)])
                lay_dc.append([float((taps[j][:NF].mean(1).abs() / taps[j][:NF].std(1)).median()) for j in (0, 7, 15, 23, 30)])
            l = np.array(lay).mean(0) * 100
            print(f"LAY {name:14s} layers 0/7/15/23/30: {l[0]:5.2f} {l[1]:5.2f} {l[2]:5.2f} {l[3]:5.2f} {l[4]:5.2f} %", flush=True)
            l, dcr = np.array(lay_c).mean(0) * 100, np.array(lay_dc).mean(0)
            print(f"LAY {name:14s}   frame means removed: {l[0]:5.2f} {l[1]:5.2f} {l[2]:5.2f} {l[3]:5.2f} {l[4]:5.2f} %;  |mean|/std of a frame "
                  f"(median): {dcr[0]:.3f} {dcr[1]:.3f} {dcr[2]:.3f} {dcr[3]:.3f} {dcr[4]:.3f}", flush=True)
        # ---- per-op profile of one layer
        if a.profile:
            lp = params.encoder.layers[a.player]
            one = E.make_layer(knobs)
            h = emb
            prof = Profiler()
            E.HOOK = prof
            try:
                o = one(cfg, h, lp)
            finally:
                E.HOOK = None
            sync(); ttnn.deallocate(o)
            tot = sum(ms for _, ms in prof.rows)
            o = one(cfg, h, lp); sync(); ttnn.deallocate(o)
            tid, lms, lo = time_trace(lambda: one(cfg, h, lp), 15)
            ttnn.release_trace(dev, tid)
            print(f"PROF {name}: layer {a.player}, {len(prof.rows)} ops, sum of ops {tot*1e3:.0f} us, whole layer as one trace {lms*1e3:.0f} us", flush=True)
            for n_, ms in prof.rows:
                print(f"PROF   {n_:18s} {ms*1e3:7.1f} us  {ms/tot*100:5.1f}%", flush=True)
        ttnn.deallocate(tin); ttnn.deallocate(emb)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "Out of Memory" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+4])[:800]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-6:], flush=True)
ttnn.close_mesh_device(dev)
