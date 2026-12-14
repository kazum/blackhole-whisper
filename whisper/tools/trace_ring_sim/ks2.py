import sys; sys.path.insert(0, sys.path[0])
from sta import simulate
for vnb, vpb in ((176, 11900), (176, 12500), (256, 11000), (512, 11900)):
  out = []
  for pad in (0, 4096):
    sz = dict(L0=(896, 31060), L1=(880 + pad, 29188), L2=(880, 29188), L3=(800, 32856), vp=(vnb, vpb))
    for k in (1, 2, 3, 4):
        r = simulate([(f"{n}.{s}", i, *sz[n]) for s in range(k) for i, n in enumerate(sz)], 70704)
        n = sum(1 for x in r if x[4] and 'diff 1)' in x[4][1])
        out.append(round(157.2 + (6.7 + 3.1 * n) / k, 1))
  print(vnb, vpb, out)
print("meas  [167.0, 160.6, 165.2, 161.0, 163.9, 163.4, 162.7, 163.2]")
