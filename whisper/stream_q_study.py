"""Host only: what storing the encoder's residual stream as bfloat16 costs, relative to what a layer adds to it.

  python3 /work/stream_q_study.py [n clips = 2]
Float model. Per layer: h (input), h1 = h + attention update, h2 = h1 + feed-forward update; the stream as the device
keeps it (per-frame mean over the model dimension removed: knob dc). Rounding h1 and h2 to bfloat16 (8 significant
bits, to nearest) against the size of the layer's update h2 - h.
"""
import json, os, sys
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
enc = hf.model.encoder
meta = json.load(open("/work/fleurs_ja/meta.json"))[:n]
ctr = lambda t: t - t.mean(-1, keepdim=True)
q16 = lambda t: t.to(torch.bfloat16).float()
rows = []
with torch.no_grad():
    for m in meta:
        audio, _ = sf.read(os.path.join("/work/fleurs_ja", m["file"]), dtype="float32")
        f = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
        hs = enc(f, output_hidden_states=True).hidden_states
        r = []
        for L, lay in enumerate(enc.layers):
            h = hs[L]
            o = lay.self_attn(lay.self_attn_layer_norm(h))[0]
            h1 = h + o
            z = lay.fc2(lay.activation_fn(lay.fc1(lay.final_layer_norm(h1))))
            h2 = h1 + z
            hc, h1c, h2c, oc, zc = ctr(h)[0], ctr(h1)[0], ctr(h2)[0], ctr(o)[0], ctr(z)[0]
            u = (h2c - hc).norm()
            e1, e2 = (q16(h1c) - h1c).norm(), (q16(h2c) - h2c).norm()
            r.append([float(hc.norm() / u), float(oc.norm() / u), float(zc.norm() / u), float(e1 / u), float(e2 / u),
                      float((q16(oc) - oc).norm() / u), float((q16(zc) - zc).norm() / u), float(e1 / oc.norm()), float(e2 / zc.norm())])
        rows.append(r)
t = torch.tensor(rows).mean(0)
print("SQ layer: |h| / |update|, |attention upd| / |update|, |ffn upd| / |update| ; rounding of h1, of h2, of the two updates themselves, in % of the layer's update ; rounding of h1 in % of the attention update, of h2 in % of the ffn update")
for L in list(range(0, 32, 2)) + [31]:
    r = t[L]
    print(f"SQ L{L:2d}: {r[0]:6.2f} {r[1]:5.2f} {r[2]:5.2f} ; {r[3]*100:5.2f} {r[4]*100:5.2f} {r[5]*100:5.2f} {r[6]*100:5.2f} % ; {r[7]*100:5.2f} {r[8]*100:5.2f} %")
m_ = t.mean(0)
print(f"SQ mean: {m_[0]:6.2f} {m_[1]:5.2f} {m_[2]:5.2f} ; {m_[3]*100:5.2f} {m_[4]*100:5.2f} {m_[5]*100:5.2f} {m_[6]*100:5.2f} % ; {m_[7]*100:5.2f} {m_[8]*100:5.2f} %")
