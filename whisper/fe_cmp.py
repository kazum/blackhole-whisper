"""compare two fe_check.py dumps: python3 fe_cmp.py off.pt on.pt"""
import sys
import torch
A, B = torch.load(sys.argv[1]), torch.load(sys.argv[2])
print("view shapes", A["shapes"])
def frames(va, vb):
    s = set()
    for j, (x, y) in enumerate(zip(va, vb)):
        s |= {(j, f) for f in (x != y).nonzero().flatten().tolist()}
    return s
def fmt(s):
    if not s:
        return "identical"
    fr = sorted({f for _, f in s}); vs = sorted({j for j, _ in s})
    return f"DIFFER views {vs} frames {fr[:6]}{'...' if len(fr) > 6 else ''} ({len(fr)} frames)"
bad = 0
for a, b in zip(A["clips"], B["clips"]):
    assert a["p"] == b["p"]
    rows = [(a["in0"][:1500] != b[f"in{r}"][:1500]).any(1).nonzero().flatten().tolist() for r in (0, 1)]
    ok = not rows[0] and not rows[1] and not frames(a["v0"], b["v0"]) and not frames(a["v0"], b["v1"])
    bad += not ok
    print(f"{a['p'].split('/')[-2][-2:]}:{a['p'].split('/')[-1]} n {a['n']} m {a['m']}->{b['m']}: input rows 0..1499 "
          f"{'identical' if not rows[0] else rows[0][:6]} / again {'identical' if not rows[1] else rows[1][:6]}; "
          f"K/V {fmt(frames(a['v0'], b['v0']))}; {A['mode']} self-repeat K/V {fmt(frames(a['v0'], a['v1']))}, "
          f"{B['mode']} self-repeat K/V {fmt(frames(b['v0'], b['v1']))}", flush=True)
print(f"SUMMARY {len(A['clips'])} clips, {len(A['clips']) - bad} with identical encoder input (both repeats) and identical K/V views")
