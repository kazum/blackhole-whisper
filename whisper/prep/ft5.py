import time, torch, numpy as np
s = torch.randn(1, 201, 1300, dtype=torch.complex64)
ref = (s.abs() ** 2).contiguous()
for nt in (16, 8, 4, 2, 1):
    torch.set_num_threads(nt)
    ts = []
    for _ in range(200):
        t0 = time.perf_counter(); m = (s.abs() ** 2).contiguous(); ts.append(time.perf_counter() - t0)
    ts2 = []
    for _ in range(200):
        t0 = time.perf_counter(); a = s.abs(); a.mul_(a); ts2.append(time.perf_counter() - t0)
    print(nt, "abs**2 %.3f ms" % (np.median(ts)*1e3), torch.equal(m, ref), " abs;mul_ %.3f ms" % (np.median(ts2)*1e3), torch.equal(a, ref))
