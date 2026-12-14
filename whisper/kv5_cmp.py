"""compare two kv5_dump.py files: python3 kv5_cmp.py a.pt b.pt"""
import sys
import torch
A, B = torch.load(sys.argv[1]), torch.load(sys.argv[2])
bad = 0
langs = {}
for a, b in zip(A["clips"], B["clips"]):
    assert a["p"] == b["p"]
    ok = a["views"] == b["views"] and a["staged"] == b["staged"]
    bad += not ok
    lg = a["p"].split("/")[-2][-2:]
    langs[lg] = langs.get(lg, 0) + 1
    if not ok:
        dv = [j for j, (x, y) in enumerate(zip(a["views"], b["views"])) if x != y]
        ds = [j for j, (x, y) in enumerate(zip(a["staged"], b["staged"])) if x != y]
        print(f"DIFF {lg}:{a['p'].split('/')[-1]} samples {a['frames']} views {dv} staged {ds}", flush=True)
fr = sorted(c["frames"] for c in A["clips"])
print(f"SUMMARY {A['mode']} vs {B['mode']}: {len(A['clips'])} clips {langs}, samples {fr[0]}..{fr[-1]}, "
      f"{len(A['clips']) - bad} with all 8 views and all 8 staged results byte-identical; staged raw bytes per tensor {A['clips'][0]['staged'][0][1]}")
