"""Host only (no device): the encoder self-attention of the float model on real clips.

  python3 /work/attn_stats.py [n clips] [layers to save, e.g. 0,7,16,31]
Prints per layer the range of the attention scores (q.k / 8) and of their row maxima, and how peaked the rows are;
saves q (scale folded in), k, v [20, 1500, 64] and the attention output [1500, 1280] of the chosen layers of clip 0 to
/work/cache/attn_L<layer>.pt (the operands for sdpa_probe.py).
"""
import json, os, sys
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
save = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 7, 16, 31]
REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
enc = hf.model.encoder
H = hf.config.encoder_attention_heads
for lang in ("ja", "en"):
    meta = json.load(open(f"/work/fleurs_{lang}/meta.json"))[:n]
    for ci, m in enumerate(meta):
        audio, _ = sf.read(f"/work/fleurs_{lang}/{m['file']}", dtype="float32")
        f = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            hs = enc(f, output_hidden_states=True).hidden_states
            for li, L in enumerate(enc.layers):
                x = L.self_attn_layer_norm(hs[li][0])
                A = L.self_attn
                S, D = x.shape
                sp = lambda t: t.reshape(S, H, D // H).permute(1, 0, 2)
                q, k, v = sp(A.q_proj(x)) * (D // H) ** -0.5, sp(A.k_proj(x)), sp(A.v_proj(x))
                s = q @ k.transpose(1, 2)                                   # [H, S, S]
                rmax = s.max(-1).values
                p = torch.softmax(s, -1)
                o = (p @ v).permute(1, 0, 2).reshape(S, D)
                top1 = p.max(-1).values
                ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
                print(f"STAT {lang}{ci} layer {li:2d}: scores min {float(s.min()):8.2f} max {float(s.max()):7.2f} | row max: min {float(rmax.min()):7.2f} "
                      f"median {float(rmax.median()):6.2f} | row sum of exp: max {float(torch.exp(s.double()).sum(-1).max()):.3g} min "
                      f"{float(torch.exp(s.double()).sum(-1).min()):.3g} | top-1 weight median {float(top1.median()):.3f}, entropy median "
                      f"{float(ent.median()):.2f} nats | |q| {float(q.abs().max()):.1f} |k| {float(k.abs().max()):.1f} |v| {float(v.abs().max()):.1f}"
                      f" rms q {float(q.pow(2).mean().sqrt()):.3f} k {float(k.pow(2).mean().sqrt()):.3f} v {float(v.pow(2).mean().sqrt()):.3f}", flush=True)
                if lang == "ja" and ci == 0 and li in save:
                    torch.save({"q": q.clone(), "k": k.clone(), "v": v.clone(), "out": o.clone()}, f"/work/cache/attn_L{li}.pt")
