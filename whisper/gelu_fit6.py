"""Host only: the chosen GELU form with one coefficient as a 16-bit immediate (kernels/gelu_p8.h).

  python3 /work/gelu_fit6.py [k=3] [m=5] [T=5.0] [imm=<index of the immediate coefficient>]
GELU(x) = relu(x) + a' q'(a')^(2^k), a' = max(-|x|, -T) (see gelu_fit5.py). Five coefficients sit in SFPU registers as
float32; one has to be loaded per row as a bfloat16 immediate (8 significant bits). Tries each coefficient (both
neighbouring bfloat16 values), refits the others, evaluates in float32 in the SFPU's order. Prints the constants.
"""
import sys
import numpy as np
from gelu_fit5 import fit, stats, r_true

OPT = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
K, M, T = int(OPT.get("k", 3)), int(OPT.get("m", 5)), float(OPT.get("T", 5.0))


def bf16_pair(v):
    b = np.float32(v).view(np.uint32)
    lo = b & np.uint32(0xFFFF0000)
    hi = lo + np.uint32(0x10000)
    return [(float(np.uint32(x).view(np.float32)), int(x >> 16)) for x in (lo, hi)]


free = fit(K, M, T)
print(f"FIT6 free: float32 max |err| {stats(free, K, T, np.float32)[0]:.2e}", flush=True)
best = None
for j in ([int(OPT["imm"])] if "imm" in OPT else range(M + 1)):
    for v, bits in bf16_pair(free[j]):
        q = fit(K, M, T, fix={j: v})
        q[j] = v
        q = np.float32(q).astype(np.float64)
        mx, bias, rms = stats(q, K, T, np.float32)
        print(f"FIT6 q{j} = {v:+.6e} (0x{bits:04x}): float32 max |err| {mx:.2e} | layers: |mean| max {bias:.2e}, rms max {rms:.2e}", flush=True)
        if best is None or mx < best[0]:
            best = (mx, j, bits, q)
mx, j, bits, q = best
print(f"FIT6 best: q{j} as bfloat16 0x{bits:04x}, max |err| {mx:.2e}; r(T) {r_true(T):.1e}")
# in a' = -a: odd coefficients change sign
qs = [(-1) ** i * q[i] for i in range(M + 1)]
print("FIT6 C++ (polynomial in a' = -a): " + ", ".join(f"Q{i} = {np.float32(qs[i]):.9e}f" for i in range(M + 1)))
bj = np.float32(qs[j]).view(np.uint32) >> 16
print(f"FIT6 immediate: Q{j} bfloat16 0x{int(bj):04x}; -T bfloat16 0x{int(np.float32(-T).view(np.uint32) >> 16):04x}")
print(f"SPEC k{K}m{M}T{T:g}i{j}:{T}:{K}:" + ",".join(f"{v:.17e}" for v in q))
