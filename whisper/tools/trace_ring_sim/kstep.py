import sys; sys.path.insert(0, sys.path[0])
from sta import simulate
RING = 70704
for pad in (0, 4096):
    sz = dict(L0=(896, 31060), L1=(880 + pad, 29188), L2=(880, 29188), L3=(800, 32856), vp=(1024, 14000))
    names = list(sz)
    for k in (1, 2, 3, 4):
        progs = [(f"{n}.{s}", i, *sz[n]) for s in range(k) for i, n in enumerate(names)]
        r = simulate(progs, RING)
        costly = [(x[0], x[4][0]) for x in r if x[4] and 'diff 1)' in x[4][1]]
        print(pad, k, len(costly), costly)
