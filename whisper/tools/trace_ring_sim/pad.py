import sys; sys.path.insert(0, sys.path[0])
from sta import simulate
RING = 112640 - 41936
base = dict(L0=(896, 34740), L1=(880, 32856), L2=(880, 32856), L3=(800, 36628), vp=(1024, 12000))
for who in ("L0", "L1", "L2", "L3"):
    prev = None
    for p in range(-4096, 8193, 16):
        progs = [(n, i, base[n][0] + (p if n == who else 0), base[n][1]) for i, n in enumerate(base)]
        if progs[[n for n in base].index(who)][2] < 16: continue
        r = simulate(progs, RING)
        key = tuple((x[0], x[4][1].split(' (')[0] if x[4] else '-') for x in r[1:4])
        if key != prev:
            print(who, "pad", p, key); prev = key
