"""Host only: which approximation of our attention kernel costs what (cached q, k, v of one layer, attn_stats.py).

  python3 /work/sdpa_emu.py [layer=16] [c=28]
All 20 heads x 1500 queries. Operands as the device stores them (8-bit block floats). Reference: exact softmax
attention on the stored operands. Variants of P = exp(scores - c):
  exact / approximate exp (tt-metal's, sdpa_probe.exp_emu); P stored as 8-bit block floats (16 keys of a query share
  an exponent) or as bfloat16 of which one multiplier pass reads 7 significant bits (cut); V rounded to 5 significant
  bits (what one pass reads of in1) or read completely.
"""
import sys
import numpy as np
import torch
import ttnn
sys.path.insert(0, "/work")
import enc_qkv

OPT = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
LAYER, C = int(OPT.get("layer", 16)), float(OPT.get("c", 28))
A_EXP, B_EXP = np.float32(256.0 * 1.4426950408889634), np.float32(32500.818359375)
BC = np.float32(B_EXP - A_EXP * np.float32(C))
rel = lambda a, b: float((a - b).norm() / b.norm())
gain = lambda a, b: float((a * b).sum() / (b * b).sum()) - 1
b8 = lambda t: ttnn.to_torch(ttnn.from_torch(t.float().reshape(1, 1, -1, t.shape[-1]), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).double().reshape(t.shape)


def exp_emu(s):
    i = torch.round(s.float() * float(A_EXP) + float(BC)).clamp(0, 32767).to(torch.int64)
    return torch.ldexp(1.0 + (i & 255).double() / 256.0, (i >> 8) - 127)


def cut(v, n):
    m, e = torch.frexp(v.double())
    return torch.ldexp(torch.trunc(m * 2 ** n) / 2 ** n, e)


d = torch.load(f"/work/cache/attn_L{LAYER}.pt")
pad = 1504 - 1500
P_ = lambda t: torch.nn.functional.pad(t.float(), (0, 0, 0, pad))
q, k, v = b8(P_(d["q"]))[:, :1500], b8(P_(d["k"]))[:, :1500], b8(P_(d["v"]))[:, :1500]        # [20, 1500, 64]
v5 = b8(enc_qkv.round_bits(P_(d["v"]), 5))[:, :1500]
s = q @ k.transpose(-1, -2)                                   # [20, 1500, 1500]
ref = torch.softmax(s, -1) @ v
true = torch.softmax(d["q"].double() @ d["k"].double().transpose(-1, -2), -1) @ d["v"].double()
print(f"EMU layer {LAYER}: scores {float(s.min()):.1f} .. {float(s.max()):.1f}; stored operands vs float ones: rel {rel(ref, true):.5f}")


def p8(p):                                                    # [20, 1500, 1500] -> 8-bit tiles (keys padded to 1504)
    pp = torch.nn.functional.pad(p.float(), (0, pad))
    return b8(pp)[..., :1500]


def run(name, p, vv, oq=None):
    o = (p @ vv) / p.sum(-1, keepdim=True)
    if oq == "o8":                                            # the output as an 8-bit block float (16 dims share an exponent)
        o = b8(o)
    elif oq == "o7c":                                         # bfloat16, of which the next matmul's pass reads 7 bits
        o = cut(o.float().to(torch.bfloat16), 7)
    print(f"EMU {name:58s} vs exact on stored: rel {rel(o, ref):.5f} gain {gain(o, ref):+.5f}; vs float operands: rel {rel(o, true):.5f}", flush=True)


pe, px = exp_emu(s), torch.exp(s - C)
run("exact exp, V complete", px, v)
run("exact exp, V 5 bits", px, v5)
run("exact exp, P 8-bit block float, V complete", p8(px), v)
run("exact exp, P bfloat16 cut to 7 bits, V complete", cut(px.float().to(torch.bfloat16), 7), v)
run("approximate exp, V complete", pe, v)
run("approximate exp, P 8-bit block float, V complete", p8(pe), v)
run("approximate exp, P 8-bit block float, V 5 bits", p8(pe), v5)
run("approximate exp, P bfloat16 cut to 7 bits, V complete", cut(pe, 7), v)
run("approximate exp, P bfloat16 cut to 7 bits, V 5 bits", cut(pe, 7), v5)
run("exact exp, P bfloat16 cut to 7 bits, V 5 bits", cut(px.float().to(torch.bfloat16), 7), v5)
run("exact, output 8-bit block float", px, v, "o8")
run("exact, output bfloat16 cut to 7 bits", px, v, "o7c")
run("approx exp, P 8-bit, V 5 bits, output 8-bit", p8(pe), v5, "o8")
run("approx exp, P bf16 cut 7, V 5 bits, output bf16 cut 7", cut(pe, 7), v5, "o7c")
run("approx exp, P bf16 cut 7, V complete, output bf16 cut 7", cut(pe, 7), v, "o7c")
p5 = enc_qkv.round_bits(pe, 5)
run("approx exp, P ROUNDED to 5 bits, V complete (roles swapped)", p5, v)
run("approx exp, P rounded to 5 bits, V complete, output bf16 cut 7", p5, v, "o7c")
run("approx exp, P rounded to 5 bits, V complete, output 8-bit", p5, v, "o8")
