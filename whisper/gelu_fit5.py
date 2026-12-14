"""Host only: GELU bump as a low-degree polynomial raised to a power of two (fewer SFPU instructions per row).

  python3 /work/gelu_fit5.py                         # scan power x degree x T
  python3 /work/gelu_fit5.py spec <k> <m> <T>        # one fit as "name:T:k:q0,q1,..." for gelu_model_test.py
GELU(x) = relu(x) - a q(a)^(2^k),  a = min(|x|, T),  q(a) = q0 + q1 a + ... + qm a^m  ~  (1 - Phi(a))^(1 / 2^k).
1 - Phi is Gaussian-like; its 2^k-th root is wider (exp(-a^2 / 2^(k+1))) and needs a lower degree, and an error of q
counts little where q is small (the tail). Minimax in the error of the GELU itself: Gauss-Newton steps, each a linear
programme. Float64 here.
"""
import sys
import numpy as np
import torch
from scipy.optimize import linprog
from scipy.special import erfc

Q = lambda a: 0.5 * erfc(a / np.sqrt(2))
r_true = lambda a: a * Q(a)
gelu = lambda x: np.maximum(x, 0) - r_true(np.abs(x))
H = torch.load("/work/cache/fc1_hist.pt")
hist = H["hist"].numpy()
edges = np.linspace(H["lo"], H["hi"], hist.shape[1] + 1)
xc = (edges[:-1] + edges[1:]) / 2
hist = hist / hist.sum(1, keepdims=True)


def fit(k, m, T, iters=12, fix=None):
    n = 2 ** k
    a = T * (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 3001)))
    u = a / T
    B = np.stack([u ** j for j in range(m + 1)], 1)
    # start: least squares of the root
    c = np.linalg.lstsq(B, Q(a) ** (1 / n), rcond=None)[0]
    best = None
    for it in range(iters):
        q0 = B @ c
        res = a * q0 ** n - r_true(a)                    # error of the bump (sign: approx - true)
        J = (a * n * q0 ** (n - 1))[:, None] * B
        one = np.ones((len(a), 1))
        A = np.block([[J, -one], [-J, -one]])
        b = np.concatenate([-res, res])
        bnd = [(None, None)] * (m + 1) + [(0, None)]
        if fix:
            for j, v in fix.items():
                bnd[j] = (v * T ** j - c[j], v * T ** j - c[j])
        r = linprog(np.concatenate([np.zeros(m + 1), [1]]), A_ub=A, b_ub=b, bounds=bnd, method="highs")
        if r.status != 0:
            break
        step = 1.0
        cur = np.abs(res).max()
        while step > 1e-3:                                # damped
            c2 = c + step * r.x[:m + 1]
            e2 = np.abs(a * (B @ c2) ** n - r_true(a)).max()
            if e2 < cur or fix:
                break
            step /= 2
        c = c + step * r.x[:m + 1]
        e = np.abs(a * (B @ c) ** n - r_true(a)).max()
        if best is None or e < best[0]:
            best = (e, c.copy())
    return best[1] / T ** np.arange(m + 1)


def ev(q, k, T, x, f=np.float64):
    x = np.asarray(x, dtype=f)
    a = np.minimum(np.abs(x), f(T))
    h = np.full_like(a, f(q[-1]))
    for c in q[-2::-1]:
        h = (h * a).astype(f) + f(c)
        h = h.astype(f)
    for _ in range(k):
        h = (h * h).astype(f)
    return (np.maximum(x, f(0)) - (h * a).astype(f)).astype(f)


def stats(q, k, T, f=np.float64):
    g = np.linspace(-10, 10, 400001)
    e = ev(q, k, T, g, f).astype(np.float64) - gelu(g.astype(f).astype(np.float64))
    eh = ev(q, k, T, xc, f).astype(np.float64) - gelu(xc.astype(f).astype(np.float64))
    return np.abs(e).max(), np.abs(hist @ eh).max(), np.sqrt(hist @ eh ** 2).max()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "spec":
        k, m, T = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
        print(f"k{k}m{m}T{T:g}:{T}:{k}:" + ",".join(f"{v:.17e}" for v in fit(k, m, T)))
        sys.exit()
    for k in (1, 2, 3):
        for m in (3, 4, 5, 6, 7):
            for T in (4.25, 4.5, 4.75, 5.0, 5.5):
                q = fit(k, m, T)
                mx, bias, rms = stats(q, k, T)
                m32 = stats(q, k, T, np.float32)
                print(f"FIT5 power {2 ** k} degree {m} T {T:4.2f}: max |err| {mx:.2e} (r(T) {r_true(T):.1e}) | layers: |mean| max {bias:.2e}, rms max {rms:.2e}"
                      f" | float32: {m32[0]:.2e} {m32[1]:.2e} {m32[2]:.2e}", flush=True)
