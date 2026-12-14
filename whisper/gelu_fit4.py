"""Host only: the degree-10 GELU bump polynomial as the SFPU can evaluate it.

  python3 /work/gelu_fit4.py [T=4.5] [n=10] [nbf=5]
GELU(x) = relu(x) + a (d1 + a (d2 + ... + a d_n)), a = min(|x|, T). The nbf highest coefficients are loaded as 16-bit
immediates (bfloat16: 8 significant bits): they are rounded one after the other, highest first, and the rest refitted
(minimax on [0, T], p(T) = r(T)). Evaluated here in float32 in the SFPU's order (each multiply-add rounded twice: the
pessimistic reading). Prints the constants for the header and a spec for gelu_model_test.py.
"""
import sys
import numpy as np
import torch
from scipy.optimize import linprog
from scipy.special import erfc

OPT = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
T, N, NBF = float(OPT.get("T", 4.5)), int(OPT.get("n", 10)), int(OPT.get("nbf", 5))
r_true = lambda a: a * 0.5 * erfc(a / np.sqrt(2))
gelu = lambda x: np.maximum(x, 0) - r_true(np.abs(x))
H = torch.load("/work/cache/fc1_hist.pt")
hist = H["hist"].numpy()
edges = np.linspace(H["lo"], H["hi"], hist.shape[1] + 1)
xc = (edges[:-1] + edges[1:]) / 2
hist = hist / hist.sum(1, keepdims=True)


def bf16(v):
    b = np.float32(v).view(np.uint32)
    b = (b + np.uint32(0x8000)) & np.uint32(0xFFFF0000)          # to nearest
    return float(b.view(np.float32)), int(b >> 16)


def fit(fix):
    """minimax fit of p(a) = sum c_k a^k to r on [0, T] with p(T) = r(T); fix: {k: c_k}"""
    a = T * (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 4001)))
    u = a / T
    B = np.stack([u ** k for k in range(1, N + 1)], 1)
    tgt = r_true(a)
    one = np.ones((len(a), 1))
    A = np.block([[B, -one], [-B, -one]])
    b = np.concatenate([tgt, -tgt])
    Aeq = np.concatenate([np.ones(N), [0]])[None]
    bnd = [(None, None)] * N + [(0, None)]
    for k, v in fix.items():
        bnd[k - 1] = (v * T ** k, v * T ** k)
    r = linprog(np.concatenate([np.zeros(N), [1]]), A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[r_true(T)], bounds=bnd, method="highs")
    assert r.status == 0, r.message
    return r.x[:N] / T ** np.arange(1, N + 1)


def ev32(d, x):
    f = np.float32
    x = np.asarray(x, dtype=np.float32)
    a = np.minimum(np.abs(x), f(T))
    h = (f(d[-1]) * a).astype(np.float32) + f(d[-2])
    for k in range(N - 3, -1, -1):
        h = ((h * a).astype(np.float32) + f(d[k])).astype(np.float32)
    return ((h * a).astype(np.float32) + np.maximum(x, f(0))).astype(np.float32)


def report(name, d):
    g = np.linspace(-10, 10, 800001)
    e = ev32(d, g).astype(np.float64) - gelu(g.astype(np.float32).astype(np.float64))
    eh = ev32(d, xc).astype(np.float64) - gelu(xc.astype(np.float32).astype(np.float64))
    bias, rms = hist @ eh, np.sqrt(hist @ eh ** 2)
    print(f"FIT4 {name:34s} max |err| {np.abs(e).max():.2e} | layers: |mean| max {np.abs(bias).max():.2e}, rms max {rms.max():.2e}", flush=True)


c = fit({})
report(f"n {N} T {T:g}, float64 coefficients", [-v for v in c])
fix = {}
for k in range(N, N - NBF, -1):
    c = fit(fix)
    fix[k] = -bf16(-c[k - 1])[0]
c = fit(fix)
d = [-v for v in c]
report(f"  {NBF} highest as bfloat16", d)
print("FIT4 T bf16", hex(bf16(T)[1]), "| fp32:", ", ".join(f"d{k + 1} {np.float32(d[k]):.9e}f" for k in range(N - NBF)),
      "| bf16:", ", ".join(f"d{k + 1} {hex(bf16(d[k])[1])} ({d[k]:.6e})" for k in range(N - NBF, N)))
print(f"SPEC n{N}T{T:g}bf{NBF}:{T}:0:" + ",".join(f"{float(np.float32(v)):.17e}" for v in d))
