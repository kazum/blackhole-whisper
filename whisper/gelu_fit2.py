"""Host only: the GELU bump polynomial of kernels/gelu_r7i.h fitted for the encoder's real fc1 pre-activations.

  python3 /work/fc1_hist.py 2      # once: the distribution (per layer) -> /work/cache/fc1_hist.pt
  python3 /work/gelu_fit2.py [scan]
GELU(x) = relu(x) + a (d1 + a (d2 + ... + a d7)),  a = min(|x|, T).  The first fit (gelu_ref.py) made the mean error
zero over N(0, 1) with T = 3.75; in the encoder the pre-activations have mean -2.2 and in some layers half of them are
below -3.75, where that fit returns -r(T) = -3e-4 instead of 0: a bias on thousands of "off" units. Here: the bump has
to end at T (p(T) = r(T), ~0), and the LP minimises  max |error| + LAM * max over layers |mean error under that layer's
distribution|. d7 and d6 are rounded to bfloat16 (they are loaded as 16-bit immediates), the others refitted.
"""
import sys
import numpy as np
import torch
from scipy.optimize import linprog
from scipy.special import erfc

r_true = lambda a: a * 0.5 * erfc(a / np.sqrt(2))            # a (1 - Phi(a)), a >= 0
gelu = lambda x: np.maximum(x, 0) - r_true(np.abs(x))
H = torch.load("/work/cache/fc1_hist.pt")
hist = H["hist"].numpy()
edges = np.linspace(H["lo"], H["hi"], hist.shape[1] + 1)
xc = (edges[:-1] + edges[1:]) / 2
hist = hist / hist.sum(1, keepdims=True)                       # per layer
N = 7


def bf16(v):
    b = np.float32(v).view(np.uint32) & np.uint32(0xFFFF0000)
    return float(b.view(np.float32)), int(b >> 16)


def fit(T, lam, fix):
    a = np.linspace(0, T, 4001)
    B = np.stack([a ** k for k in range(1, N + 1)], 1)         # p(a) = sum c_k a^k, the model of r
    tgt = r_true(a)
    ah = np.minimum(np.abs(xc), T)
    Bh = hist @ np.stack([ah ** k for k in range(1, N + 1)], 1)             # [layers, N]: mean of p under each layer
    th = hist @ r_true(np.abs(xc))
    k = N
    # variables: c (N), e, b ; minimise e + lam b ; |B c - tgt| <= e ; |Bh c - th| <= b ; p(T) = r(T)
    one, zero = np.ones((len(a), 1)), np.zeros((len(a), 1))
    oneh, zeroh = np.ones((len(th), 1)), np.zeros((len(th), 1))
    A = np.block([[B, -one, zero], [-B, -one, zero], [Bh, zeroh, -oneh], [-Bh, zeroh, -oneh]])
    b = np.concatenate([tgt, -tgt, th, -th])
    Aeq = np.concatenate([[T ** kk for kk in range(1, N + 1)], [0, 0]])[None]
    beq = [r_true(T)]
    bnd = [(None, None)] * k + [(0, None), (0, None)]
    for i, v in fix.items():
        bnd[i - 1] = (v, v)
    r = linprog(np.concatenate([np.zeros(k), [1, lam]]), A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=bnd, method="highs")
    return r.x[:k]


def ev32(d, T, x):
    """as the SFPU does it: fp32 multiply-adds in the order of gelu_r7i.h (d = [d1..d7])"""
    f = np.float32
    x = np.asarray(x, dtype=np.float32)
    a = np.minimum(np.abs(x), f(T))
    h = f(d[6]) * a + f(d[5])
    for kk in (4, 3, 2, 1, 0):
        h = (h * a + f(d[kk])).astype(np.float32)
    return (h * a + np.maximum(x, f(0))).astype(np.float32)


def report(name, fn):
    g = np.linspace(-10, 10, 400001)
    e = fn(g).astype(np.float64) - gelu(g)
    eh = fn(xc).astype(np.float64) - gelu(xc)
    bias = hist @ eh
    rms = np.sqrt(hist @ eh ** 2)
    print(f"FIT {name:26s} max |err| {np.abs(e).max():.2e} | under the layers' distributions: mean error max {np.abs(bias).max():.2e} "
          f"(layer {int(np.abs(bias).argmax())}), all layers pooled {bias.mean():+.2e}; rms max {rms.max():.2e}, pooled {np.sqrt((rms ** 2).mean()):.2e}", flush=True)


def full(T, lam):
    c = fit(T, lam, {})
    d7, _ = bf16(-c[6])
    c = fit(T, lam, {7: -d7})
    d6, _ = bf16(-c[5])
    c = fit(T, lam, {7: -d7, 6: -d6})
    return [-v for v in c]


OLD = [-4.963073372e-01, 3.697790869e-01, 7.843405715e-02, -1.678369741e-01, 6.862242212e-02, -1.208496094e-02, 8.087158203e-04]
tanh_form = lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
report("tanh form (exact)", tanh_form)
report("first fit, T 3.75", lambda x: ev32(OLD, 3.75, x))
if "scan" in sys.argv:
    for T in (4.0, 4.25, 4.5, 4.75, 5.0, 5.5):
        for lam in (1.0, 10.0, 100.0):
            report(f"T {T} lam {lam:g}", lambda x: ev32(full(T, lam), T, x))
else:
    T, lam = float(sys.argv[1]) if len(sys.argv) > 1 else 4.5, float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    d = full(T, lam)
    report(f"T {T} lam {lam:g}", lambda x: ev32(d, T, x))
    print("FIT T bf16", hex(bf16(T)[1]), "| d1..d5 fp32:", ", ".join(f"{np.float32(v):.9e}f" for v in d[:5]),
          "| d6 bf16", hex(bf16(d[5])[1]), f"({d[5]:.9e}) | d7 bf16", hex(bf16(d[6])[1]), f"({d[6]:.9e})")
