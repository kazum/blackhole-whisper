import json, sys, torch, difflib
for lang in ("ja", "en"):
    d = torch.load(f"/work/cache/nll_{lang}.pt")
    npre = len(d["prefix"])
    for pre in sys.argv[1:]:
        recs = {json.loads(l)["file"]: json.loads(l) for l in open(f"/work/cer_debug/{pre}_{lang}.jsonl")}
        out = []
        for j, r in enumerate(d["rows"]):
            g = [int(v) for v in r["g"]["ids"][npre:]]
            h = list(recs[r["file"]]["ids"])
            if h and h[-1] != g[-1]:
                h = h + [g[-1]]
            sm = difflib.SequenceMatcher(None, g, h, autojunk=False)
            un = len(g) - sum(b.size for b in sm.get_matching_blocks())
            if un:
                out.append((un, len(g), len(h), j))
        out.sort(reverse=True)
        print(lang, pre, "differing clips (unmatched float tokens / float tokens / pipeline tokens / clip):", out[:14])
