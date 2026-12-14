"""fc1 on real activations: tt-metal's program against ours, each compared with float64 computed from ITS OWN input.

  cd /tt && python3 /work/fc1_real.py [--clip N] [--lang ja] [variant ...]        (default: fast8 fast8k)

One clip through the encoder, eagerly; in every layer the fc1 input (LN2 output, as on the device) and the fc1 output
are read back. Reference = GELU(x @ W8 + b) in float64 with the 8-bit weights as the device holds them, for the tanh
form (what both programs implement) and the erf form (what PyTorch computes).
Reported per layer: |y - ref| / |ref|, the largest absolute error, and the mean absolute error in bands of the
pre-activation (the tails are where a GELU approximation can go wrong and where random test data never goes).
"""
import argparse, json, math, os, sys
import numpy as np
import soundfile as sf
import torch
import ttnn
from transformers import WhisperForConditionalGeneration, WhisperProcessor
sys.path.insert(0, "/work")
import enc_variants as E
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F
from models.demos.audio.whisper.demo import demo as D

ap = argparse.ArgumentParser()
ap.add_argument("variants", nargs="*", default=["fast8", "fast8k"])
ap.add_argument("--clip", type=int, default=0)
ap.add_argument("--lang", default="ja")
ap.add_argument("--ref16", action="store_true", help="reference from the bfloat16 weights (8-bit rounding counts as error)")
ap.add_argument("--layers", default="0,4,8,12,16,20,24,28,31")
a = ap.parse_intermixed_args()
a.layers = [int(v) for v in a.layers.split(",")]

REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
cfg = hf.config
m = json.load(open(f"/work/fleurs_{a.lang}/meta.json"))[a.clip]
audio, _ = sf.read(f"/work/fleurs_{a.lang}/{m['file']}", dtype="float32")
feats = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
BANDS = [(-1e9, -6), (-6, -3), (-3, -1), (-1, 1), (1, 3), (3, 6), (6, 1e9)]

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    mapper = ttnn.ReplicateTensorToMesh(dev)
    params, head, kv, cross = D.init_conditional_generation_tt_model(hf.to(torch.bfloat16), cfg, dev, mapper, max_seq_len=32)
    ttnn.deallocate(head)
    print("RES bands of the pre-activation: " + " ".join(f"[{lo if lo > -1e8 else '-inf'},{hi if hi < 1e8 else 'inf'})" for lo, hi in BANDS), flush=True)
    for name in a.variants:
        knobs, fr = E.resolve(name)
        k = {**E.STOCK, **knobs}
        E.set_front_end(**fr)
        encoder = E.make_encoder(knobs)
        state = dict(layer=-1, x=None, rows=[])

        def hook(op, fn):
            out = fn()
            if op == "ln2":
                state["layer"] += 1
                if state["layer"] in a.layers:
                    state["x"] = ttnn.to_torch(out).double().reshape(-1, cfg.d_model)[:1500]
            elif op == "fc1" and state["layer"] in a.layers:
                li = state["layer"]
                p = params.encoder.layers[li]
                y = ttnn.to_torch(out).double().reshape(-1, 4 * cfg.d_model)[:1500]
                w = ttnn.to_torch(p.fc1.weight if a.ref16 else E._w(p.fc1.weight, "fc1", k)).double().reshape(cfg.d_model, 4 * cfg.d_model)
                b = ttnn.to_torch(p.fc1.bias).double().reshape(-1)
                pre = state["x"] @ w + b
                tanh = 0.5 * pre * (1 + torch.tanh(math.sqrt(2 / math.pi) * (pre + 0.044715 * pre ** 3)))
                erf = 0.5 * pre * (1 + torch.erf(pre / math.sqrt(2)))
                rel = lambda r: float((y - r).norm() / r.norm())
                err = (y - tanh).abs()
                bands = []
                for lo, hi in BANDS:
                    sel = (pre >= lo) & (pre < hi)
                    bands.append((float(sel.double().mean()), float(err[sel].mean()) if sel.any() else 0.0, float((y - tanh)[sel].mean()) if sel.any() else 0.0))
                gain = float((y * tanh).sum() / (tanh * tanh).sum()) - 1
                state["gain"] = state.get("gain", []) + [gain]
                print(f"RES {name:8s} layer {li:2d}: vs tanh form {rel(tanh)*100:6.3f}%  gain {gain*100:+.3f}%  vs erf form {rel(erf)*100:6.3f}%  max abs {float(err.max()):.4f} "
                      f"(|pre| max {float(pre.abs().max()):.1f}, x max {float(state['x'].abs().max()):.1f})  mean abs err per band "
                      + " ".join(f"{e:.1e}" for _, e, _ in bands) + "  mean signed " + " ".join(f"{s:+.1e}" for _, _, s in bands), flush=True)
                state["rows"].append((rel(tanh), rel(erf)))
            return out
        E.HOOK = hook
        emb = F.preprocess_encoder_inputs(cfg, feats.unsqueeze(1), parameters=params.encoder, device=dev,
                                          weights_mesh_mapper=mapper, input_mesh_mapper=mapper)
        out = encoder(cfg, emb, parameters=params.encoder)
        E.HOOK = None
        ttnn.deallocate(out, force=True)
        r = np.array(state["rows"])
        print(f"RES {name:8s} mean over {len(r)} layers: vs tanh form {r[:,0].mean()*100:.3f}%  vs erf form {r[:,1].mean()*100:.3f}%  gain {np.mean(state['gain'])*100:+.3f}%", flush=True)
except Exception as ex:  # noqa
    import traceback
    lines = [l.strip() for l in str(ex).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(ex))
    print(f"ERR {type(ex).__name__}: {msg[:1200]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(ex.__traceback__)][-5:], flush=True)
ttnn.close_mesh_device(dev)
