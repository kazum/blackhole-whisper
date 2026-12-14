"""per-clip view of an enc_nll result file: how the KL is distributed over clips, robust comparisons"""
import glob, sys, numpy as np, torch
f = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("/work/cache/nll_res_*.pt"))[-1]
res = torch.load(f, weights_only=False)
names = list(res)
base = names[0]
print("file", f, "variants", names)
rng = np.random.default_rng(0)
for lang in ("ja", "en"):
    print(f"== {lang}")
    for n in names:
        r = res[n][lang]
        k = r[:, 1] / r[:, 0]                      # per-clip KL per token
        o = np.argsort(-k)
        top = ", ".join(f"{i}:{k[i]:.2f}" for i in o[:8])
        fl = r[:, 2]
        print(f"{n:22s} per-clip KL/token: median {np.median(k)*1e3:8.3f} e-3  mean {k.mean()*1e3:8.2f} e-3  p90 {np.percentile(k, 90)*1e3:8.2f}  "
              f"clips > 0.5: {(k > 0.5).sum():3d}  share of the total KL in the 5 worst clips {r[o[:5], 1].sum() / r[:, 1].sum():.2f}  clips with flips {(fl > 0).sum()}")
        print(f"   worst clips (index:KL/token): {top}")
    # robust paired comparisons against the base
    b = res[base][lang]
    kb = b[:, 1] / b[:, 0]
    for n in names[1:]:
        r = res[n][lang]
        k = r[:, 1] / r[:, 0]
        d = np.log(k + 1e-6) - np.log(kb + 1e-6)
        idx = rng.integers(0, len(d), (4000, len(d)))
        bs = np.median(d[idx], axis=1)
        bm = d[idx].mean(1)
        w = (k < kb).sum(), (k > kb).sum()
        print(f"   {n:22s} vs {base}: log-ratio of per-clip KL: median {np.median(d):+.3f} ({np.percentile(bs, 2.5):+.3f} .. {np.percentile(bs, 97.5):+.3f}), "
              f"mean {d.mean():+.3f} ({np.percentile(bm, 2.5):+.3f} .. {np.percentile(bm, 97.5):+.3f}); clips closer to float {w[0]}, farther {w[1]}")
