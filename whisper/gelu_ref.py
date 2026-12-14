"""Host-only numerical design of cheap SFPU GELU approximations (no device).

  docker exec ttw python3 /work/gelu_ref.py [fit]

Reference: exact GELU x * Phi(x). Two families, both minimax-fitted with an LP on a dense grid over [-8, 8] with
the constraint that the mean error over N(0, 1) is zero:
  R(n, T):  GELU ~ relu(x) - p(min(|x|, T)),  p a degree-n polynomial in a = min(|x|, T)   (p ~ a * (1 - Phi(a)))
  P(m, T):  GELU ~ x * (0.5 + c * q(c^2)),     c = clamp(x, -T, T), q of degree m in c^2     (odd poly for Phi)
Errors are evaluated with float32 Horner (as on the SFPU) on the grid and on N(0, 1) samples.
"""
import sys
import numpy as np
import torch
from scipy.optimize import linprog

GRID = np.linspace(-8, 8, 160001)
rng = np.random.default_rng(1)
NS = rng.standard_normal(2_000_000)


def gelu(x):
    t = torch.from_numpy(np.asarray(x, dtype=np.float64))
    return torch.nn.functional.gelu(t).numpy()


def gelu_tanh(x):
    t = torch.from_numpy(np.asarray(x, dtype=np.float64))
    return torch.nn.functional.gelu(t, approximate="tanh").numpy()


# Monte-Carlo weights for the zero-mean constraint: E[err] over N(0,1) as a quadrature on a fine grid
QX = np.linspace(-8, 8, 32001)
QW = np.exp(-QX ** 2 / 2) / np.sqrt(2 * np.pi) * (QX[1] - QX[0])


def basis(form, n, T, x):
    x = np.asarray(x, dtype=np.float64)
    if form == "R":                    # approx = relu(x) - sum c_k a^k
        a = np.minimum(np.abs(x), T)
        B = -np.stack([a ** k for k in range(n + 1)], 1)
        base = np.maximum(x, 0)
    else:                              # approx = x*0.5 + x * sum c_k c^(2k+1)
        c = np.clip(x, -T, T)
        B = np.stack([x * c ** (2 * k + 1) for k in range(n + 1)], 1)
        base = 0.5 * x
    return B, base


def fit(form, n, T, zero_mean=True, c0zero=False, fix=None):
    xs = np.concatenate([np.linspace(-8, 8, 8001), np.linspace(-T - 0.5, T + 0.5, 8001)])
    B, base = basis(form, n, T, xs)
    tgt = gelu(xs) - base
    k = B.shape[1]
    # variables: c (k), e ; minimize e s.t. |B c - tgt| <= e
    cobj = np.zeros(k + 1); cobj[-1] = 1
    A = np.block([[B, -np.ones((len(xs), 1))], [-B, -np.ones((len(xs), 1))]])
    b = np.concatenate([tgt, -tgt])
    Aeq = beq = None
    if zero_mean:
        Bq, baseq = basis(form, n, T, QX)
        Aeq = np.concatenate([QW @ Bq, [0]])[None]
        beq = [QW @ (gelu(QX) - baseq)]
    bnd = [(None, None)] * k + [(0, None)]
    if c0zero:
        bnd[0] = (0, 0)
    for i, v in (fix or {}).items():                        # coefficients pinned (e.g. to a bf16 value)
        bnd[i] = (v, v)
    r = linprog(cobj, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=bnd, method="highs")
    return r.x[:k]


def ev32(form, coef, T, x):
    """float32 evaluation as the SFPU would do it (Horner, fp32 MADs)."""
    f = np.float32
    x = np.asarray(x, dtype=np.float32)
    c = [f(v) for v in coef]
    if form == "R":
        a = np.minimum(np.abs(x), f(T))
        p = np.full_like(a, c[-1])
        for ck in c[-2::-1]:
            p = p * a + ck
        return (x * f(0.5) + (a if False else np.abs(x)) * f(0.5)) - p
    cc = np.clip(x, f(-T), f(T))
    s = cc * cc
    q = np.full_like(s, c[-1])
    for ck in c[-2::-1]:
        q = q * s + ck
    phi = cc * q + f(0.5)
    return x * phi


def stats(y, x):
    e = y.astype(np.float64) - gelu(x.astype(np.float32).astype(np.float64))
    return float(np.abs(e).max()), float(e.mean()), float(np.sqrt((e ** 2).mean()))


def bf16(y):
    t = torch.from_numpy(np.asarray(y, dtype=np.float32)).to(torch.bfloat16).float()
    return t.numpy()


def report(name, fn):
    g, s = fn(GRID.astype(np.float32)), fn(NS.astype(np.float32))
    a, b = stats(g, GRID), stats(s, NS)
    print(f"{name:28s} grid max {a[0]:.2e} mean {a[1]:+.1e} rms {a[2]:.1e} | N01 max {b[0]:.2e} mean {b[1]:+.1e} rms {b[2]:.1e}")


if __name__ == "__main__" and "exp2" not in sys.argv:
    if "scan" in sys.argv:
        for n in (4, 5, 6, 7):
            for T in (2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5):
                c = fit("R", n, T, c0zero=True)
                report(f"R0 n={n} T={T}", lambda x: ev32("R", c, T, x))
        for n in (3, 4, 5):
            for T in (3.0, 3.25, 3.5, 3.75, 4.0):
                c = fit("P", n, T)
                report(f"P n={n} T={T}", lambda x: ev32("P", c, T, x))
        sys.exit()
    report("gelu_tanh (exact tanh form)", lambda x: gelu_tanh(x.astype(np.float64)))
    report("bf16(exact)", lambda x: bf16(gelu(x.astype(np.float64))))
    for form, n, T in [("R", 4, 3.0), ("R", 5, 3.0), ("R", 5, 3.5), ("R", 6, 3.5), ("R", 6, 4.0), ("R", 7, 4.0),
                       ("P", 3, 3.0), ("P", 4, 3.0), ("P", 4, 3.5), ("P", 5, 3.5), ("P", 5, 4.0), ("P", 6, 4.0)]:
        c = fit(form, n, T)
        report(f"{form} n={n} T={T}", lambda x: ev32(form, c, T, x))
        if "-v" in sys.argv:
            print("   coef", [f"{v:.10e}" for v in c])


def exp2_poly3():
    """2^f ~ 1 + a1 f + a2 f^2 + a3 f^3 on [0,1): minimax relative error with zero mean; a2, a3 rounded to bf16
    after scaling by 2^(-23k) (they load with one SFPLOADI), a1 refitted afterwards (it lives in a Prgm register)."""
    f = np.linspace(0, 1, 20001)[:-1]
    t = 2.0 ** f

    def lp(cols, rhs, eq=True):
        B = np.stack(cols, 1) / t[:, None]
        k = B.shape[1]
        A = np.block([[B, -np.ones((len(f), 1))], [-B, -np.ones((len(f), 1))]])
        b = np.concatenate([rhs / t, -rhs / t])
        Aeq = np.concatenate([B.mean(0), [0]])[None] if eq else None
        beq = [(rhs / t).mean()] if eq else None
        c = np.zeros(k + 1); c[-1] = 1
        return linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=[(None, None)] * k + [(0, None)], method="highs").x
    a = lp([f, f ** 2, f ** 3], t - 1)
    tb = lambda v: float(torch.tensor(v, dtype=torch.float32).to(torch.bfloat16).float())
    c2, c3 = tb(a[1] * 2.0 ** -46), tb(a[2] * 2.0 ** -69)
    a1 = lp([f], t - 1 - c2 * 2.0 ** 46 * f ** 2 - c3 * 2.0 ** 69 * f ** 3)[0]
    a1 = min(a1, 1 - 2.0 ** -20 - c2 * 2.0 ** 46 - c3 * 2.0 ** 69)      # keep p < 2 for every mantissa (setexp)
    c1 = float(np.float32(a1 * 2.0 ** -23))
    p = 1 + c1 * 2.0 ** 23 * f + c2 * 2.0 ** 46 * f ** 2 + c3 * 2.0 ** 69 * f ** 3
    rel = p / t - 1
    print(f"exp2 deg3: c1 {c1:.10e} c2 {c2:.10e} c3 {c3:.10e}; rel err max {np.abs(rel).max():.2e} mean {rel.mean():+.1e}, range [{p.min():.5f}, {p.max():.5f}]")


if __name__ == "__main__" and "exp2" in sys.argv:
    exp2_poly3()


def bf16v(v):
    return float(torch.tensor(v, dtype=torch.float32).to(torch.bfloat16).float())


if __name__ == "__main__" and "r6b" in sys.argv:
    # R6, T = 3.5, with c6 rounded to bf16 (loaded with one SFPLOADI per row) and the rest refitted
    c = fit("R", 6, 3.5, c0zero=True)
    c = fit("R", 6, 3.5, c0zero=True, fix={6: bf16v(c[6])})
    report("R0 n=6 T=3.5 c6 bf16", lambda x: ev32("R", c, 3.5, x))
    print("   d_k = -c_k:", " ".join(f"{-v:.9e}" for v in c[1:]), f"(d6 bf16 bits 0x{np.float32(-c[6]).view(np.uint32) >> 16:04x})")


if __name__ == "__main__" and "r7b" in sys.argv:
    # R7, T = 3.75, with c7 then c6 rounded to bf16 (one SFPLOADI each per row) and the rest refitted
    c = fit("R", 7, 3.75, c0zero=True)
    c = fit("R", 7, 3.75, c0zero=True, fix={7: bf16v(c[7])})
    c = fit("R", 7, 3.75, c0zero=True, fix={7: c[7], 6: bf16v(c[6])})
    report("R0 n=7 T=3.75 c7 c6 bf16", lambda x: ev32("R", c, 3.75, x))
    print("   d_k = -c_k:", " ".join(f"{-v:.9e}" for v in c[1:]),
          f"(d7 0x{np.float32(-c[7]).view(np.uint32) >> 16:04x}, d6 0x{np.float32(-c[6]).view(np.uint32) >> 16:04x})")
