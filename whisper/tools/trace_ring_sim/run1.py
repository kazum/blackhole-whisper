import sys; sys.path.insert(0, sys.path[0])
from sta import simulate
RING = 112640 - 41936
L0 = ("L0", 0, 896, 34740); L1 = ("L1", 1, 368 + 512, 32856); L2 = ("L2", 2, 368 + 512, 32856); L3 = ("L3", 3, 800, 36628)
VP = ("vp", 4, 1024, int(sys.argv[1]) if len(sys.argv) > 1 else 12000)
for ring in (RING, RING - 2048, RING + 2048):
    print("ring", ring)
    for r in simulate([L0, L1, L2, L3, VP], ring): print("  ", r)
