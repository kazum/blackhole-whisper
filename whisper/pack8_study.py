"""Host only: how the packer turns float32 DEST values into 8-bit block floats (data: gelu_probe.py out8).

  python3 /work/pack8_study.py
A block = 16 values of a row sharing one exponent. Per block the step the device used is inferred from the stored
values (the largest power of two dividing all of them, cross-checked against the block's largest |x|).
"""
import torch

d = torch.load("/work/cache/pack8.pt")
x, o = d["x"].double(), d["o"].double()
mx = x.abs().amax(1, keepdim=True)
e = torch.frexp(mx)[1]                                   # mx in [2^(e-1), 2^e)
for de in (0, 1):                                        # candidate steps: 2^(e-7), 2^(e-6)
    step = torch.ldexp(torch.ones_like(mx), e - 7 + de)
    k = o / step
    ok = ((k - k.round()).abs().amax(1) < 1e-9) & (k.abs().amax(1) <= 127)
    print(f"PK step 2^(e-7+{de}): blocks whose stored values are all multiples of it and fit 7 bits: {int(ok.sum())} of {len(ok)}")
step0 = torch.ldexp(torch.ones_like(mx), e - 7)
k0 = o / step0
fits0 = ((k0 - k0.round()).abs().amax(1) < 1e-9) & (k0.abs().amax(1) <= 127)
odd0 = (k0.round().abs() % 2 == 1).any(1)                # proves the finer step was used
print(f"PK blocks that certainly use the step of their largest |x| (an odd multiple occurs): {int((fits0 & odd0).sum())}; "
      f"blocks that cannot (a value is no multiple of it): {int((~fits0).sum())}")
for name, sel, st in (("finer step, certain", fits0 & odd0, step0), ("coarser step", ~fits0, step0 * 2)):
    if sel.sum() == 0:
        continue
    xs, os_, ss = x[sel], o[sel], st[sel]
    r = xs.abs() / ss
    q = os_.abs() / ss
    fr = r - torch.floor(r)
    up = q - torch.floor(r)                              # 0 = cut, 1 = rounded up
    print(f"PK {name}: {int(sel.sum())} blocks; mean (|stored| - |x|) / step {float((q - r).mean()):+.4f}; "
          f"largest |x| / step of these blocks {float((xs.abs().amax(1) / ss[:, 0]).min()):.2f} .. {float((xs.abs().amax(1) / ss[:, 0]).max()):.2f}")
    for lo, hi in ((0, 0.25), (0.25, 0.45), (0.45, 0.499), (0.499, 0.501), (0.501, 0.55), (0.55, 0.75), (0.75, 1.0)):
        m = (fr >= lo) & (fr < hi)
        if m.sum():
            print(f"PK     fraction {lo:.3f}..{hi:.3f}: {int(m.sum()):8d} values, rounded up {float(up[m].mean()):.4f}")
# the block exponent: which blocks take the coarser step?
r0 = mx[:, 0] / step0[:, 0]                              # in [64, 128)
co = ~fits0
print(f"PK coarser step taken when max |x| / step is in {float(r0[co].min()) if co.any() else float('nan'):.3f} .. {float(r0[co].max()) if co.any() else float('nan'):.3f}; "
      f"finer (certain) when in {float(r0[fits0 & odd0].min()):.3f} .. {float(r0[fits0 & odd0].max()):.3f}")
