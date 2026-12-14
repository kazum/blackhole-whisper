import sys; sys.path.insert(0, sys.path[0])
from sta import simulate
RING = 70704
dbg = len(sys.argv) > 1 and sys.argv[1] == "dbg"
base = dict(L0=(896, 34740), L1=(880, 32856), L2=(880, 32856), L3=(800, 36628), vp=(1024, 14000)) if dbg else \
       dict(L0=(896, 31060), L1=(880, 29188), L2=(880, 29188), L3=(800, 32856), vp=(1024, 14000))
for who in ("L0", "L1", "L2", "L3", "vp"):
    prev = None
    for p in range(0, 12001, 16):
        progs = [(n, i, base[n][0] + (p if n == who else 0), base[n][1]) for i, n in enumerate(base)]
        r = simulate(progs, RING)
        key = tuple((x[0], x[4][1].split(' (')[0].replace('waits for ', '') if x[4] else '-') for x in r[1:])
        if key != prev:
            print(who, "pad", p, key); prev = key
