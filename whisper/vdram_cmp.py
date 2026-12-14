"""Compare the teacher-forced logits saved by two vdram_test.py runs (matched by token id).
python3 vdram_cmp.py <a.pt> <b.pt>"""
import sys
import torch
a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2])
ia = {int(t): i for i, t in enumerate(a["tokens"])}
perm = torch.tensor([ia[int(t)] for t in b["tokens"]])
n = same = 0
dmax, pmin = 0.0, 1.0
for k, lb in b["logits"].items():
    la = a["logits"][k][:, perm]
    same += int((la.argmax(1) == lb.argmax(1)).sum()); n += la.shape[0]
    dmax = max(dmax, float((la - lb).abs().max()))
    for x, y in zip(la, lb):
        pmin = min(pmin, float(torch.corrcoef(torch.stack([x.double(), y.double()]))[0, 1]))
    print(f"  {k}: positions {la.shape[0]}, max |a-b| {float((la - lb).abs().max()):.4f}, mean |a-b| {float((la - lb).abs().mean()):.5f}, "
          f"bit-identical positions {int((la == lb).all(1).sum())}")
print(f"RES {sys.argv[1]} vs {sys.argv[2]}: {len(b['tokens'])} tokens, argmax equal {same}/{n}, max abs difference {dmax:.4f}, pcc min {pmin:.6f}")
