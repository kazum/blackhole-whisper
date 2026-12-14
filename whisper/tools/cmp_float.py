"""pipeline transcripts (ids) of a run vs the float model's greedy ids of the nll cache (first clips of the test sets)"""
import json, sys, torch
for lang in ("ja", "en"):
    d = torch.load(f"/work/cache/nll_{lang}.pt")
    npre = len(d["prefix"])
    for pre in sys.argv[1:]:
        recs = {json.loads(l)["file"]: json.loads(l) for l in open(f"/work/cer_debug/{pre}_{lang}.jsonl")}
        n = same = tok = dtok = 0
        import difflib
        for r in d["rows"]:
            if r["file"] not in recs:
                continue
            g = [int(v) for v in r["g"]["ids"][npre:]]
            h = list(recs[r["file"]]["ids"])
            if h and h[-1] != g[-1]:
                h = h + [g[-1]]
            n += 1; same += g == h; tok += len(g)
            sm = difflib.SequenceMatcher(None, g, h, autojunk=False)
            dtok += len(g) - sum(b.size for b in sm.get_matching_blocks())
        print(f"{lang} {pre}: {n} clips, identical to the float model's greedy ids {same}, float tokens without a match {dtok} of {tok} ({dtok / max(tok, 1) * 1e3:.1f} /1000)")
