import sys; sys.path.insert(0, sys.path[0])
from sta import simulate
RING = int(sys.argv[1]) if len(sys.argv) > 1 else 112640 - 41936
sz = dict(L0=(896, 34740), L1=(880, 32856), L2=(880, 32856), L3=(800, 36628), vp=(1024, 12000))
for a in sys.argv[2:]:
    n, nb, b = a.split(":"); sz[n] = (int(nb), int(b))
for r in simulate([(n, i, *sz[n]) for i, n in enumerate(sz)], RING):
    n = r[0]; print(f"{n}: nb {r[1]}..{r[1]+sz[n][0]} bin {r[2]}..{r[2]+sz[n][1]} {r[4]}")
