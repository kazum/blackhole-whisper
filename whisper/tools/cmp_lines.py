import json, sys
a = [json.loads(l) for l in open(sys.argv[1])]; b = [json.loads(l) for l in open(sys.argv[2])]
k = next(k for k in ("ids", "tokens", "hyp_ids") if k in a[0])
same = sum(x[k] == y[k] for x, y in zip(a, b))
print(f"CMPL {sys.argv[1].split('/')[-1]} vs {sys.argv[2].split('/')[-1]}: {len(a)} / {len(b)} lines, '{k}' identical on {same}, errors {sum('error' in x for x in a)} / {sum('error' in x for x in b)}")
