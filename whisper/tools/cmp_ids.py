import json, sys
a, b = ({r["file"]: r for r in map(json.loads, open(p))} for p in sys.argv[1:3])
k = sorted(set(a) & set(b))
same = sum(a[f]["ids"] == b[f]["ids"] for f in k)
print(f"CMP {sys.argv[1].split('/')[-1]} vs {sys.argv[2].split('/')[-1]}: ids identical on {same}/{len(k)} clips")
