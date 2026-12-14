"""Edge-case table: per clip, each system's text (or '-' if missing), ids v24 = v12 = v24b, pipeline flags.
usage (container): python3 edge_table.py <ja|en>   (vNN: the pipeline state that ran; v24b: a second run of v24)"""
import json, os, sys
lang = sys.argv[1]
P = f"edge_{lang}"
meta = json.load(open(f"/work/heldout/{P}/meta.json"))
def load(t):
    p = f"/work/cer_debug/ho_{P}_{t}.jsonl"
    return {r["file"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}
R = {t: load(t) for t in ("v24", "v12", "v24b", "ref", "v100d", "v100b1")}
strip = lambda ids: [i for i in ids if i != 50257] if ids is not None else None
for m in meta:
    f = m["file"]
    a, b, c = (R[t].get(f) for t in ("v24", "v12", "v24b"))
    same = (a is not None and b is not None and a["ids"] == b["ids"]) if a and b else None
    same2 = (a["ids"] == c["ids"]) if a and c else None
    sref = (strip(a["ids"]) == strip(R["ref"][f]["ids"])) if a and f in R["ref"] else None
    print(f"### {f} case={m['case']} dur={m['dur_s']}s src={m.get('src')}")
    if a:
        print(f"   v24 tokens {a['tokens']} wall {a['wall_ms']:.1f} ms fb {a['fallback']} rewinds {a['rewinds']} early {a['early_stop']} cr {a['cr']:.2f}"
              f" | ids v24=v12 {same} v24=v24b {same2} v24=ref {sref}")
    for t in ("v24", "v12", "ref", "v100d", "v100b1"):
        r = R[t].get(f)
        print(f"   {t:6s} {(repr(r['hyp'][:160]) if r is not None else '-')}" + (f" [tok {r['tokens']}]" if r is not None and 'tokens' in r and t != 'v24' else ""))
