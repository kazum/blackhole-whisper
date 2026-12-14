"""Host-only study (no device): what does folding the encoder layer norms into the weights of the next matmul cost?

  cd /tt && HF_HUB_OFFLINE=1 python3 /work/ln_fold_study.py [--clips 2] [--layers 0,4,8,16,24,31]

LN(h) @ W + b = r (h - mu) gamma @ W + (beta @ W + b), r = rsqrt(var + eps) per frame. Three ways to hold it:
  a  as today:    x = bf16(LN(h)),            W8  = 8-bit(W)
  b  gamma fold:  x = bf16(r (h - mu)),       W8  = 8-bit(gamma W),            bias beta @ W + b
  c  + centering: x = bf16(r h),              W8  = 8-bit(center(gamma W)),    bias beta @ W + b   (mean removed by the weights)
for fc1 (our program: W^T rounded to 8 bits, 16 inputs of one output share an exponent; products exact) and for the
attention q/k/v matmul (tt-metal's layout: 16 outputs of one input share an exponent; LoFi: 7 significant bits of x,
5 of the weight, truncated). Error = |y - ref| / |ref| against float64 with the unrounded weights.
"""
import argparse, json, sys
import soundfile as sf
import torch
import ttnn
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ap = argparse.ArgumentParser()
ap.add_argument("--clips", type=int, default=2)
ap.add_argument("--layers", default="0,4,8,16,24,31")
a = ap.parse_args()
LAYERS = [int(v) for v in a.layers.split(",")]
REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
enc = hf.model.encoder
BFP8, TILE = ttnn.bfloat8_b, ttnn.TILE_LAYOUT


def q8(t):                                   # [R, C] float -> 8-bit block float (16 values of a row share an exponent)
    r, c = t.shape
    return ttnn.to_torch(ttnn.from_torch(t.float().reshape(1, 1, r, c), dtype=BFP8, layout=TILE)).double().reshape(r, c)


bf16 = lambda t: t.to(torch.bfloat16).double()


def trunc(t, bits):                          # keep the top `bits` significant bits of |t|
    m, e = torch.frexp(t.double())
    s = 2.0 ** bits
    return torch.ldexp(torch.trunc(m * s) / s, e)


rel = lambda y, ref: float((y - ref).norm() / ref.norm())
feats = []
for lang in ("ja", "en")[:a.clips]:
    m = json.load(open(f"/work/fleurs_{lang}/meta.json"))[0]
    audio, _ = sf.read(f"/work/fleurs_{lang}/{m['file']}", dtype="float32")
    feats.append(proc(audio, sampling_rate=16000, return_tensors="pt").input_features)

cap = {}


def grab(name):
    def f(mod, inp):
        cap.setdefault(name, []).append(inp[0].detach().double().reshape(-1, inp[0].shape[-1]))
    return f


for i, l in enumerate(enc.layers):
    l.self_attn_layer_norm.register_forward_pre_hook(grab(("ln1", i)))
    l.final_layer_norm.register_forward_pre_hook(grab(("ln2", i)))
enc.layer_norm.register_forward_pre_hook(grab(("post", 0)))
with torch.no_grad():
    for f in feats:
        enc(f)

print("RES |mu|/sigma per frame (median / 99% / max), gamma |.| (min / median / max), over all layers:")
for kind in ("ln1", "ln2", "post"):
    rows = []
    for (k, i), hs in sorted(cap.items()):
        if k != kind:
            continue
        h = torch.cat(hs)
        ms = (h.mean(1).abs() / h.std(1))
        ln = enc.layer_norm if kind == "post" else getattr(enc.layers[i], "self_attn_layer_norm" if kind == "ln1" else "final_layer_norm")
        g = ln.weight.detach().abs()
        rows.append((i, float(ms.median()), float(ms.quantile(0.99)), float(ms.max()), float(g.min()), float(g.median()), float(g.max()),
                     float(h.std(1).median()), float(h.abs().max())))
    for r_ in rows:
        if kind == "post" or r_[0] in LAYERS:
            print(f"RES   {kind} layer {r_[0]:2d}: |mu|/sigma {r_[1]:.4f} / {r_[2]:.4f} / {r_[3]:.4f}; gamma {r_[4]:.4f} / {r_[5]:.3f} / {r_[6]:.2f}; "
                  f"sigma median {r_[7]:.2f}, max |h| {r_[8]:.1f}")
    print(f"RES   {kind} worst layer: |mu|/sigma max {max(r_[3] for r_ in rows):.4f}, 99% {max(r_[2] for r_ in rows):.4f}")

print("RES fc1 (W^T 8-bit, exact products), pre-activation error a / b / c; q/k/v (LoFi model) error a / b / c:")
for i in LAYERS:
    L = enc.layers[i]
    out = [f"layer {i:2d}:"]
    for kind, lnm, lin in (("fc1", L.final_layer_norm, [L.fc1]), ("qkv", L.self_attn_layer_norm, [L.self_attn.q_proj, L.self_attn.k_proj, L.self_attn.v_proj])):
        h = torch.cat(cap[("ln2" if kind == "fc1" else "ln1", i)])
        g, be = lnm.weight.detach().double(), lnm.bias.detach().double()
        W = torch.cat([l_.weight.detach().double().t() for l_ in lin], 1)                      # [1280, out]
        b = torch.cat([(l_.bias.detach().double() if l_.bias is not None else torch.zeros(l_.weight.shape[0], dtype=torch.float64)) for l_ in lin])
        mu = h.mean(1, keepdim=True)
        r = torch.rsqrt(h.var(1, unbiased=False, keepdim=True) + 1e-5)
        xh = (h - mu) * r
        ref = (xh * g + be) @ W + b
        gW = g[:, None] * W
        cW = gW - gW.mean(0, keepdim=True)
        b2 = be @ W + b
        if kind == "fc1":
            qs = lambda w_: q8(w_.t().contiguous()).t()
            ya = bf16(xh * g + be) @ qs(W) + b
            yb = bf16(xh) @ qs(gW) + b2
            yc = bf16(h * r) @ qs(cW) + b2
            yw = (xh * g + be) @ qs(W) + b                       # weights' rounding alone
            ywb = xh @ qs(gW) + b2
            out.append(f"fc1 {rel(ya, ref):.5f} / {rel(yb, ref):.5f} / {rel(yc, ref):.5f} (weights alone {rel(yw, ref):.5f} / {rel(ywb, ref):.5f});")
        else:
            lo = lambda x_, w_: trunc(x_, 7) @ trunc(q8(w_), 5)
            ya = lo(bf16(xh * g + be), W) + b
            yb = lo(bf16(xh), gW) + b2
            yc = lo(bf16(h * r), cW) + b2
            gain = lambda y: float((y * ref).sum() / (ref * ref).sum()) - 1
            out.append(f"qkv {rel(ya, ref):.5f} / {rel(yb, ref):.5f} / {rel(yc, ref):.5f} (gain {gain(ya):+.4f} / {gain(yb):+.4f} / {gain(yc):+.4f})")
    print("RES   " + " ".join(out), flush=True)
