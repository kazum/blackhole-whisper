import sys; sys.path.insert(0, sys.path[0])
from sta import simulate
RING = 70704
pad = int(sys.argv[1]) if len(sys.argv) > 1 else 0
sz = dict(L0=(896, 31060), L1=(880 + pad, 29188), L2=(880, 29188), L3=(800, 32856), vp=(1024, 14000))
names = list(sz)
for k in (1, 2, 3):
    progs = [(f"{n}.{s}", i, *sz[n]) for s in range(k) for i, n in enumerate(names)]
    r = simulate(progs, RING)
    print(k, [(x[0], x[3], x[4][1] if x[4] else '-') for x in r])
