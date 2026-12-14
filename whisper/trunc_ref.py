"""Host only (PyTorch fp32): how much does running the encoder on the first N frames (instead of the 30-s padded 1500)
change the encoder output on those frames?   python3 /work/trunc_ref.py [n_clips]"""
import json, os, sys
import numpy as np, soundfile as sf, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
enc = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval().model.encoder
meta = json.load(open("/work/fleurs_ja/meta.json"))[:int(sys.argv[1]) if len(sys.argv) > 1 else 2]
rel = lambda a, b: float((a - b).norm() / b.norm())
with torch.no_grad():
    for m in meta:
        audio, _ = sf.read(os.path.join("/work/fleurs_ja", m["file"]), dtype="float32")
        f = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
        full = enc(f).last_hidden_state[0]
        fe = torch.nn.functional.gelu(enc.conv2(torch.nn.functional.gelu(enc.conv1(f)))).permute(0, 2, 1)
        na = int(m["dur_s"] * 50)
        row = []
        for N in (1000, 750, 500):
            x = fe[:, :N] + enc.embed_positions.weight[:N]
            for L in enc.layers:
                o = L(x, None); x = o[0] if isinstance(o, tuple) else o
            y = enc.layer_norm(x)[0]
            k = min(N, na)
            row.append(f"N={N}: all {rel(y, full[:N])*100:5.1f}% / audio frames {rel(y[:k], full[:k])*100:5.1f}%")
        print(f"TRUNC {m['file']} {m['dur_s']:.1f} s ({na} frames)  " + "  ".join(row), flush=True)
