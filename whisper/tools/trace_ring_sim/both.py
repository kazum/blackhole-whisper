import sys; sys.path.insert(0, sys.path[0])
from sta import simulate
for who in ("L0", "L1", "L2", "L3", "vp"):
    prev = None
    for pad in range(0, 16000, 64):
        sz = dict(L0=(896, 31060), L1=(880, 29188), L2=(880, 29188), L3=(800, 32856), vp=(256, 11000))
        nb, b = sz[who]; sz[who] = (nb + pad, b)
        res = []
        for k in (1, 2):
            r = simulate([(f"{n}.{s}", i, *sz[n]) for s in range(k) for i, n in enumerate(sz)], 70704)
            res.append(sum(1 for x in r if x[4] and 'diff 1)' in x[4][1]))
        if res != prev:
            print(who, pad, res); prev = res
