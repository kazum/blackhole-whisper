import sys; sys.path.insert(0, sys.path[0])
from sta import simulate
RING = 112640 - 41936
L0 = ("L0", 0, 896, 34740); L1 = ("L1", 1, 880, 32856); L2 = ("L2", 2, 880, 32856); L3 = ("L3", 3, 800, 36628); VP = ("vp", 4, 1024, 12000)
prev = None
for d in range(-8192, 40000, 64):
    r = simulate([L0, L1, L2, L3, VP], RING + d)
    key = tuple((x[0], x[4][1] if x[4] else None) for x in r)
    if key != prev:
        print(d, RING + d, key); prev = key
