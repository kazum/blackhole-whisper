"""Debug: run the encoder of a variant eagerly on one clip and report non-finite values after every op.

  cd /tt && HF_HUB_OFFLINE=1 python3 /work/enc_dbg.py fast8t [--ops 30]
"""
import argparse, json, os, sys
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
ap.add_argument("variant")
ap.add_argument("--clips", default="/work/fleurs_ja")
ap.add_argument("--ops", type=int, default=24)
ap.add_argument("--only", default="", help="read back only the outputs of these ops (comma separated); others run untouched")
a = ap.parse_args()
REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
cfg = hf.config
m = json.load(open(os.path.join(a.clips, "meta.json")))[0]
audio, _ = sf.read(os.path.join(a.clips, m["file"]), dtype="float32")
feat = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
n_ops = [0]


class Stop(Exception):
    pass


def hook(name, fn):
    out = fn()
    if isinstance(out, (tuple, list)) or (a.only and name not in a.only.split(",")):
        n_ops[0] += 1
        return out
    t = ttnn.to_torch(out).float()
    t2 = t.reshape(-1, t.shape[-1])
    bad = ~torch.isfinite(t2)
    msg = f"OP {n_ops[0]:3d} {name:14s} shape {list(t.shape)} max|.| {float(t2[~bad].abs().max()):9.3f} non-finite {int(bad.sum())}"
    if bad.any():
        rows, cols = bad.any(1).nonzero().flatten(), bad.any(0).nonzero().flatten()
        msg += f": rows {rows[:5].tolist()}..{rows[-3:].tolist()} ({len(rows)}), columns {cols[:5].tolist()}..{cols[-3:].tolist()} ({len(cols)})"
        if name == "fc1":
            torch.save(dict(y=t2, x=hook.last), "/work/cer_debug/enc_dbg_fc1.pt")
    if bad.any() or name in ("fc1", "add2") or n_ops[0] < 11:
        print(msg, flush=True)
    hook.last = t2
    n_ops[0] += 1
    if n_ops[0] >= a.ops:
        raise Stop()
    return out


try:
    mapper = ttnn.ReplicateTensorToMesh(dev)
    params, head, kv, cross = D.init_conditional_generation_tt_model(hf.to(torch.bfloat16), cfg, dev, mapper, max_seq_len=32)
    ttnn.deallocate(head)
    knobs, fr = E.resolve(a.variant)
    E.set_front_end(**fr)
    encoder = E.make_encoder(knobs)
    emb = F.preprocess_encoder_inputs(cfg, feat.unsqueeze(1), parameters=params.encoder, device=dev,
                                      weights_mesh_mapper=mapper, input_mesh_mapper=mapper)
    E.HOOK = hook
    try:
        encoder(cfg, emb, parameters=params.encoder)
    except Stop:
        pass
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    print(f"ERR {type(e).__name__}: {' | '.join(lines[:4])[:800]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-6:], flush=True)
ttnn.close_mesh_device(dev)
