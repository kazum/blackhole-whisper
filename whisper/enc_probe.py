"""Which numeric setting of tt-metal's Whisper encoder costs accuracy? Encoder output against PyTorch float32.
  cd /tt && python3 /work/enc_probe.py <clip_dir> <n_clips> [variant ...]"""
import json, os, sys, time
import numpy as np
import soundfile as sf
import torch
import ttnn
from transformers import WhisperForConditionalGeneration, WhisperProcessor
sys.path.insert(0, "/work")
import enc_variants as E
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F
from models.demos.audio.whisper.demo import demo as D

REPO = "openai/whisper-large-v3-turbo"
clip_dir, n = sys.argv[1], int(sys.argv[2])
VARIANTS = E.VARIANTS
names = sys.argv[3:] or list(VARIANTS)

proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
meta = json.load(open(os.path.join(clip_dir, "meta.json")))[:n]
feats, ref_front, ref_layers, ref_out = [], [], [], []
enc = hf.model.encoder
with torch.no_grad():
    for m in meta:
        audio, _ = sf.read(os.path.join(clip_dir, m["file"]), dtype="float32")
        f = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
        feats.append(f)
        fe = torch.nn.functional.gelu(enc.conv2(torch.nn.functional.gelu(enc.conv1(f)))).permute(0, 2, 1)[0]
        ref_front.append(fe)
        o = enc(f, output_hidden_states=True)
        ref_layers.append([h[0] for h in o.hidden_states[1:]])          # 32 layer outputs (before the final norm)
        ref_out.append(o.last_hidden_state[0])
print(f"INFO {n} clips, reference computed; |front| rms {float(ref_front[0].pow(2).mean().sqrt()):.3f}, "
      "stream rms/max after layers 7, 15, 23, 30: " + ", ".join(f"{float(ref_layers[0][j].pow(2).mean().sqrt()):.2f}/{float(ref_layers[0][j].abs().max()):.0f}" for j in (7, 15, 23, 30)) + ", "
      f"|out| rms {float(ref_out[0].pow(2).mean().sqrt()):.3f}", flush=True)
cfg = hf.config
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
rel = lambda a, b: float((a - b).norm() / b.norm())
try:
    mapper = ttnn.ReplicateTensorToMesh(dev)
    params, head, kv, cross = D.init_conditional_generation_tt_model(hf.to(torch.bfloat16), cfg, dev, mapper, max_seq_len=32)
    ttnn.deallocate(head)
    for name in names:
        knobs, front = VARIANTS[name]
        E.set_front_end(**front)
        rows = []
        for i in range(n):
            taps = []
            encoder = E.make_encoder(knobs, taps)
            emb = F.preprocess_encoder_inputs(cfg, feats[i].unsqueeze(1), parameters=params.encoder, device=dev,
                                              weights_mesh_mapper=mapper, input_mesh_mapper=mapper)
            fe = ttnn.to_torch(emb).float().reshape(-1, cfg.d_model)
            out = ttnn.to_torch(encoder(cfg, emb, parameters=params.encoder)).float().reshape(-1, cfg.d_model)
            lay = [rel(taps[j], ref_layers[i][j]) for j in (0, 7, 15, 23, 30)]
            pcc = float(np.mean([np.corrcoef(out[t].numpy(), ref_out[i][t].numpy())[0, 1] for t in range(0, 1500, 25)]))
            rows.append([rel(fe, ref_front[i])] + lay + [rel(out, ref_out[i]), pcc])
        r = np.array(rows).mean(0)
        print(f"RES {name:15s} front {r[0]*100:5.2f}%  layers 0/7/15/23/30: {r[1]*100:5.2f} {r[2]*100:5.2f} {r[3]*100:5.2f} {r[4]*100:5.2f} "
              f"{r[5]*100:5.2f}%  output {r[6]*100:5.2f}% (max {np.array(rows)[:,6].max()*100:5.2f}%)  frame pcc {r[7]:.5f}", flush=True)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "Out of Memory" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+4])[:800]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-6:], flush=True)
ttnn.close_mesh_device(dev)
