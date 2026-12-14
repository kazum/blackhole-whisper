"""Host only: how exact can the GELU bump polynomial be made, by degree (see gelu_fit2.py for the setting).

  python3 /work/gelu_fit3.py                       # scan degree x T, minimax on [0, T], p(T) = r(T), nothing beyond
  python3 /work/gelu_fit3.py spec <n> <T>          # one fit as an argument for gelu_model_test.py
GELU(x) = relu(x) - p(a), a = min(|x|, T), p(a) = sum_{k=1..n} c_k a^k.  Beyond T the error is r(T) - r(|x|) <= r(T).
Float64 coefficients here (rounding them to what the SFPU can load comes after the choice of n and T).
"""
import sys
import numpy as np
import torch
from scipy.optimize import linprog
from scipy.special import erfc

r_true = lambda a: a * 0.5 * erfc(a / np.sqrt(2))
gelu = lambda x: np.maximum(x, 0) - r_true(np.abs(x))
H = torch.load("/work/cache/fc1_hist.pt")
hist = H["hist"].numpy()
edges = np.linspace(H["lo"], H["hi"], hist.shape[1] + 1)
xc = (edges[:-1] + edges[1:]) / 2
hist = hist / hist.sum(1, keepdims=True)


def fit(n, T):
    # Chebyshev nodes are denser at the ends; scale a to [0, 1] for conditioning
    a = T * (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 3001)))
    u = a / T
    B = np.stack([u ** k for k in range(1, n + 1)], 1)
    tgt = r_true(a)
    one = np.ones((len(a), 1))
    A = np.block([[B, -one], [-B, -one]])
    b = np.concatenate([tgt, -tgt])
    Aeq = np.concatenate([np.ones(n), [0]])[None]
    r = linprog(np.concatenate([np.zeros(n), [1]]), A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[r_true(T)],
                bounds=[(None, None)] * n + [(0, None)], method="highs")
    return r.x[:n] / T ** np.arange(1, n + 1)            # c_k


def ev(c, T, x):
    a = np.minimum(np.abs(x), T)
    p = np.zeros_like(a)
    for ck in c[::-1]:
        p = (p + ck) * a
    return np.maximum(x, 0) - p


if len(sys.argv) > 1 and sys.argv[1] == "spec":
    n, T = int(sys.argv[2]), float(sys.argv[3])
    c = fit(n, T)
    print(f"n{n}T{T:g}:{T}:0:" + ",".join(f"{-v:.17e}" for v in c))
    sys.exit()
g = np.linspace(-10, 10, 400001)
for T in (3.75, 4.0, 4.25, 4.5, 4.75, 5.0):
    for n in (7, 8, 9, 10, 11, 12, 13):
        c = fit(n, T)
        e = ev(c, T, g) - gelu(g)
        eh = ev(c, T, xc) - gelu(xc)
        bias = hist @ eh
        rms = np.sqrt(hist @ eh ** 2)
        print(f"FIT3 T {T:4.2f} n {n:2d}: max |err| {np.abs(e).max():.2e} (r(T) {r_true(T):.1e}) | layers: |mean| max {np.abs(bias).max():.2e}, rms max {rms.max():.2e}", flush=True)
