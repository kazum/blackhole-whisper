"""Host only: what ONE numeric approximation in the encoder does to the decoder's predictions (float model, everything
else exact). The measure of enc_nll.py (needs its prep cache): KL(float || modified) of the next-token distribution
on the float model's greedy path, flips of the most likely token, dNLL of the reference text.

  python3 /work/enc_kl_model.py [--n 20] [--langs ja,en] spec ...
spec = flags joined by "+":
  attention  qkv8   q, k, v stored as 8-bit block floats (16 values of a row share an exponent)
             exp    tt-metal's approximate exp instead of the softmax's (C = 28)
             p8     the weights exp(..) as 8-bit block floats;  p7c: as bfloat16 of which a pass reads 7 bits (cut)
             v5     v rounded to 5 significant bits;  k5: k
             o8     the attention's output (before out_proj) as 8-bit block floats;  o7c: bfloat16, 7 bits read (cut)
  stream     s16    the residual stream (per-frame mean removed) rounded to bfloat16 after both additions of a layer
             s16d   the same in the layers 20.. only
  weights    w8:<names>   8-bit block-float weights (names of qkv / out_proj / fc1 / fc2 joined by ",")
             w5:<names>   weights rounded to 5 significant bits (what one multiplier pass reads), then 8-bit
  inputs     x7:<names>   the matmul's input cut to 7 significant bits (one pass over a bfloat16 input; no g7)
"""
import argparse, json, os, sys, time
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper import modeling_whisper as MW

ap = argparse.ArgumentParser()
ap.add_argument("specs", nargs="+")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--langs", default="ja,en")
a = ap.parse_intermixed_args()
LANGS = a.langs.split(",")
REPO = "openai/whisper-large-v3-turbo"
torch.set_num_threads(16)
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32, attn_implementation="eager").eval()
enc, dec, proj = hf.model.encoder, hf.model.decoder, hf.proj_out
C = 28.0
A_EXP, B_EXP = np.float32(256.0 * 1.4426950408889634), np.float32(32500.818359375)
BC = float(np.float32(B_EXP - A_EXP * np.float32(C)))


def exp_emu(s):
    i = torch.round(s * float(A_EXP) + BC).clamp(0, 32767).to(torch.int32)
    return torch.ldexp(1.0 + (i & 255).float() / 256.0, (i >> 8) - 127)


def bfp8(x):
    """8-bit block float: 16 values along the last axis share the exponent of their largest; 7-bit magnitudes"""
    sh = x.shape
    pad = (-sh[-1]) % 16
    y = torch.nn.functional.pad(x, (0, pad)).reshape(*sh[:-1], -1, 16)
    e = torch.frexp(y.abs().amax(-1, keepdim=True))[1]
    step = torch.ldexp(torch.ones((), dtype=x.dtype), e - 7)
    return (torch.round(y / step).clamp(-127, 127) * step).reshape(*sh[:-1], -1)[..., :sh[-1]]


def sig(x, nbits, trunc=False):
    m, e = torch.frexp(x)
    m = m * 2 ** nbits
    return torch.ldexp((torch.trunc(m) if trunc else torch.round(m)) / 2 ** nbits, e)


q16 = lambda t: t.to(torch.bfloat16).float()
ORIG_ATT = MW.eager_attention_forward
ORIG_W = {}


def install(spec):
    """returns the list of hook handles"""
    f = set(spec.split("+")) - {"exact"}
    hooks = []
    opt = {t.split(":")[0]: set(t.split(":")[1].split(",")) for t in f if ":" in t}

    def attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
        if module.is_decoder:
            return ORIG_ATT(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
        assert scaling == 1.0 and attention_mask is None
        if "qkv8" in f:
            query, key, value = bfp8(query), bfp8(key), bfp8(value)
        if "k5" in f:
            key = sig(key, 5)
        if "v5" in f:
            value = sig(value, 5)
        s = query @ key.transpose(2, 3)
        if "exp" not in f and not ({"p8", "p7c"} & f):
            w = torch.softmax(s, -1)
            out = w @ value
        else:
            w = exp_emu(s - C) if "exp" in f else torch.exp(s - C)
            if "p8" in f:
                w = bfp8(w)
            if "p7c" in f:
                w = sig(q16(w), 7, True)
            out = (w @ value) / w.sum(-1, keepdim=True)
        if "o8" in f:
            out = bfp8(out)
        if "o7c" in f:
            out = sig(q16(out), 7, True)
        return out.transpose(1, 2).contiguous(), w
    MW.eager_attention_forward = attn if f & {"qkv8", "k5", "v5", "exp", "p8", "p7c", "o8", "o7c"} else ORIG_ATT

    if f & {"s16", "s16d"}:
        def rnd(L):
            def pre(mod, args):
                if "s16" in f or L >= 20:
                    h = args[0]
                    m = h.mean(-1, keepdim=True)
                    h.copy_(q16(h - m) + m)                 # in place: the caller's residual is the same tensor
            return pre
        for L, lay in enumerate(enc.layers):
            hooks.append(lay.final_layer_norm.register_forward_pre_hook(rnd(L)))                  # h1
            nxt = enc.layers[L + 1].self_attn_layer_norm if L + 1 < len(enc.layers) else enc.layer_norm
            hooks.append(nxt.register_forward_pre_hook(rnd(L)))                                   # h2
    # weights
    for lay_i, lay in enumerate(enc.layers):
        mods = {"qkv": [lay.self_attn.q_proj, lay.self_attn.k_proj, lay.self_attn.v_proj], "out_proj": [lay.self_attn.out_proj],
                "fc1": [lay.fc1], "fc2": [lay.fc2]}
        for name, ms in mods.items():
            for m in ms:
                if id(m) not in ORIG_W:
                    ORIG_W[id(m)] = m.weight.data.clone()
                w = ORIG_W[id(m)]
                if name in opt.get("w5", ()):
                    w = bfp8(sig(w.T, 5)).T                 # (device layout: [in, out], blocks along out)
                elif name in opt.get("w8", ()):
                    w = bfp8(w.T).T
                m.weight.data = w.clone()
                if name in opt.get("x7", ()):
                    hooks.append(m.register_forward_pre_hook(lambda mod, args: (sig(q16(args[0]), 7, True),)))
    return hooks


def feats_of(lang, file):
    audio, _ = sf.read(f"/work/fleurs_{lang}/{file}", dtype="float32")
    return proc(audio, sampling_rate=16000, return_tensors="pt").input_features


def logp_of(enc_out, ids):
    h = dec(input_ids=ids[None, :-1], encoder_hidden_states=enc_out[None]).last_hidden_state
    return torch.log_softmax(proj(h)[0].double(), -1)


data = {lang: torch.load(f"/work/cache/nll_{lang}.pt") for lang in LANGS}
for lang in LANGS:
    data[lang]["rows"] = data[lang]["rows"][:a.n]
    data[lang]["feats"] = [feats_of(lang, r["file"]) for r in data[lang]["rows"]]
res = {}
rng = np.random.default_rng(0)
with torch.no_grad():
    for spec in a.specs:
        hooks = install(spec)
        rows, errs, t0 = [], [], time.time()
        for lang in LANGS:
            npre = len(data[lang]["prefix"])
            for row, f in zip(data[lang]["rows"], data[lang]["feats"]):
                eo = enc(f).last_hidden_state[0]
                g, r = row["g"], row["r"]
                lp = logp_of(eo, g["ids"])[npre - 1:]
                idx = g["idx"].long()
                q = lp.gather(1, idx)
                qrest = torch.log1p(-q.exp().sum(-1).clamp(max=1 - 1e-12))
                p, prest = g["lp"].double(), g["rest"].double()
                kl = (p.exp() * (p - q)).sum(-1) + prest.exp() * (prest - qrest)
                flips = (lp.argmax(-1) != idx[:, 0]).sum()
                lr = logp_of(eo, r["ids"])[npre - 1:]
                dnll = (r["lp_tok"].double() - lr.gather(1, r["ids"][npre:, None])[:, 0]).sum()
                rows.append([len(kl), float(kl.sum()), float(flips), float(dnll), len(lr)])
        for h in hooks:
            h.remove()
        r = np.array(rows)
        res[spec] = r
        idx = rng.integers(0, len(r), (2000, len(r)))
        b = r[idx, 1].sum(1) / r[idx, 0].sum(1)
        print(f"KLM {spec:40s} {len(r):3d} clips {int(r[:, 0].sum()):5d} tokens: KL {r[:, 1].sum() / r[:, 0].sum() * 1e3:8.4f} e-3 "
              f"({np.percentile(b, 2.5) * 1e3:.4f} .. {np.percentile(b, 97.5) * 1e3:.4f})  flips {r[:, 2].sum() / r[:, 0].sum() * 1e3:6.2f} /1000  "
              f"dNLL(ref) {r[:, 3].sum() / r[:, 4].sum() * 1e3:+8.4f} e-3   [{time.time() - t0:.0f} s]", flush=True)
install("exact")
