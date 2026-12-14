"""The two updates of one encoder layer on the device against the float model on the same input: the attention
block's (out_proj output) and the feed-forward block's (fc2 output), each with its relative error and its GAIN (the
regression coefficient of the device's update on the exact one, minus 1: a systematic scale error).

  cd /tt && python3 /work/enc_block_err.py [--n 2] [--layers 0,4,8,16,24] variant ...
The layer gets the float model's own input of that layer (rounded to bfloat16, as the stream stores it); the float
reference is computed from the same rounded input. The feed-forward block of the device sees the device's own
attention update, so its error contains what the attention's error does to it. Frame means are removed on both
sides (the variants with dc do not produce them).
"""
import argparse, json, os, sys, types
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
ap.add_argument("variants", nargs="+")
ap.add_argument("--clips", default="/work/fleurs_ja")
ap.add_argument("--n", type=int, default=2)
ap.add_argument("--layers", default="0,4,8,16,24")
a = ap.parse_intermixed_args()
LAYERS = [int(v) for v in a.layers.split(",")]

REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
cfg = hf.config
enc = hf.model.encoder
meta = json.load(open(os.path.join(a.clips, "meta.json")))[:a.n]
pos = enc.embed_positions.weight.detach()
ref = {}                                                   # (clip, layer) -> (input - pos as stored, attention update, ffn update)
with torch.no_grad():
    for i, m in enumerate(meta):
        audio, _ = sf.read(os.path.join(a.clips, m["file"]), dtype="float32")
        f = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
        hs = enc(f, output_hidden_states=True).hidden_states
        for L in LAYERS:
            lay = enc.layers[L]
            e = (hs[L][0] - pos).to(torch.bfloat16).float()
            h = (e + pos)[None]
            o = lay.self_attn(lay.self_attn_layer_norm(h))[0]
            h1 = h + o
            z = lay.fc2(lay.activation_fn(lay.fc1(lay.final_layer_norm(h1))))
            ref[(i, L)] = (e, o[0], z[0])
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
ctr = lambda t: t - t.mean(1, keepdim=True)
rel = lambda x, y: float((x - y).norm() / y.norm())
gain = lambda x, y: float((x * y).sum() / (y * y).sum()) - 1
got = {}


def hook(name, fn):
    r = fn()
    if name in ("out_proj", "fc2"):
        got[name] = ttnn.to_torch(r).float().reshape(-1, cfg.d_model)[:1500]
    return r


try:
    mapper = ttnn.ReplicateTensorToMesh(dev)
    params, head, kv, cross = D.init_conditional_generation_tt_model(hf.to(torch.bfloat16), cfg, dev, mapper, max_seq_len=32)
    ttnn.deallocate(head)
    for name in a.variants:
        knobs, fr = E.resolve(name)
        rows = {L: [] for L in LAYERS}
        for L in LAYERS:
            one = types.SimpleNamespace(layers=[params.encoder.layers[L]], embed_positions=params.encoder.embed_positions,
                                        layer_norm=params.encoder.layer_norm)
            for i in range(a.n):
                e, o_ref, z_ref = ref[(i, L)]
                x = ttnn.from_torch(e.reshape(1, 1500, cfg.d_model), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                got.clear()
                E.HOOK = hook
                try:
                    ttnn.deallocate(E.make_encoder(knobs)(cfg, x, parameters=one))
                finally:
                    E.HOOK = None
                ttnn.deallocate(x)
                o, z = ctr(got["out_proj"]), ctr(got["fc2"])
                rows[L].append([rel(o, ctr(o_ref)), gain(o, ctr(o_ref)), rel(z, ctr(z_ref)), gain(z, ctr(z_ref))])
        r = {L: np.array(v).mean(0) * 100 for L, v in rows.items()}
        mean = np.mean([r[L] for L in LAYERS], 0)
        print(f"BE {name}", flush=True)
        print("BE   attention update: err " + " ".join(f"L{L} {r[L][0]:5.2f}" for L in LAYERS) + f" | mean {mean[0]:5.2f} %;  gain "
              + " ".join(f"{r[L][1]:+5.2f}" for L in LAYERS) + f" | mean {mean[1]:+5.2f} %", flush=True)
        print("BE   ffn update:       err " + " ".join(f"L{L} {r[L][2]:5.2f}" for L in LAYERS) + f" | mean {mean[2]:5.2f} %;  gain "
              + " ".join(f"{r[L][3]:+5.2f}" for L in LAYERS) + f" | mean {mean[3]:+5.2f} %", flush=True)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "Out of Memory" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+4])[:800]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-6:], flush=True)
ttnn.close_mesh_device(dev)
