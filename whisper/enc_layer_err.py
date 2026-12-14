"""One encoder layer at a time on the device, fed with the float model's own input of that layer: the error a
variant adds per layer, without what the layers before it did (enc_speed.py: errors through the whole encoder).

  cd /tt && python3 /work/enc_layer_err.py [--n 2] [--layers 0,4,8,16,24,31] variant ...
Per variant and layer: |device layer output - float layer output| / |float layer output - float layer input|, i.e.
relative to what the layer itself adds to the stream (frame means removed on both sides: the variants with dc keep
the stream free of them), and the same relative to the whole output.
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
ap.add_argument("--layers", default="0,4,8,16,24,31")
a = ap.parse_intermixed_args()
LAYERS = [int(v) for v in a.layers.split(",")]

REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
cfg = hf.config
enc = hf.model.encoder
meta = json.load(open(os.path.join(a.clips, "meta.json")))[:a.n]
hid = []
with torch.no_grad():
    for m in meta:
        audio, _ = sf.read(os.path.join(a.clips, m["file"]), dtype="float32")
        f = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
        hs = [h[0] for h in enc(f, output_hidden_states=True).hidden_states]             # [0] = input of layer 0
        o = enc.layers[-1](hs[-2][None], None)                                           # (the last entry is after the final norm)
        hs[-1] = (o[0] if isinstance(o, tuple) else o)[0]
        hid.append(hs)
pos = enc.embed_positions.weight.detach()
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
ctr = lambda t: t - t.mean(1, keepdim=True)
rel = lambda x, y: float(x.norm() / y.norm())
try:
    mapper = ttnn.ReplicateTensorToMesh(dev)
    params, head, kv, cross = D.init_conditional_generation_tt_model(hf.to(torch.bfloat16), cfg, dev, mapper, max_seq_len=32)
    ttnn.deallocate(head)
    for name in a.variants:
        knobs, fr = E.resolve(name)
        res = {}
        for L in LAYERS:
            one = types.SimpleNamespace(layers=[params.encoder.layers[L]], embed_positions=params.encoder.embed_positions,
                                        layer_norm=params.encoder.layer_norm)
            rows = []
            for i in range(a.n):
                x = ttnn.from_torch((hid[i][L] - pos).reshape(1, 1500, cfg.d_model), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                taps = []
                ttnn.deallocate(E.make_encoder(knobs, taps)(cfg, x, parameters=one))
                ttnn.deallocate(x)
                d = ctr(taps[0][:1500]) - ctr(hid[i][L + 1])
                rows.append([rel(d, ctr(hid[i][L + 1] - hid[i][L])), rel(d, ctr(hid[i][L + 1]))])
            res[L] = np.array(rows).mean(0) * 100
        print(f"LE {name:34s} of the layer's update: " + " ".join(f"L{L} {res[L][0]:5.2f}" for L in LAYERS) +
              f" | mean {np.mean([res[L][0] for L in LAYERS]):5.2f} %  || of the output: " + " ".join(f"{res[L][1]:5.2f}" for L in LAYERS) + " %", flush=True)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "Out of Memory" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+4])[:800]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-6:], flush=True)
ttnn.close_mesh_device(dev)
