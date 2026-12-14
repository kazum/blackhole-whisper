"""Character error rate of each result file in cer/ against the FLEURS references, plus agreement and latency.

usage (inside the container): python3 /work/cer_eval.py
Normalisation: NFKC, lower-case, drop everything that is not a letter or digit (punctuation, spaces, symbols).
"""
import glob, json, os, statistics as st, unicodedata
import jiwer

D = "/work"
meta = {m["file"]: m for m in json.load(open(f"{D}/fleurs_ja/meta.json"))}


def norm(s):
    s = unicodedata.normalize("NFKC", s or "").lower()
    return "".join(c for c in s if unicodedata.category(c)[0] in ("L", "N"))


res = {}
for p in sorted(glob.glob(f"{D}/cer/*.jsonl")):
    res[os.path.basename(p)[:-6]] = {r["file"]: r for r in map(json.loads, open(p))}
files = sorted(meta)
refs = [norm(meta[f]["ref"]) for f in files]
base = res.get("bh_stock")
print(f"EVAL {len(files)} clips, {sum(len(r) for r in refs)} reference characters, {sum(meta[f]['dur_s'] for f in files)/60:.1f} min")
for name, r in res.items():
    hyps = [norm(r[f]["hyp"]) for f in files]
    cer = jiwer.cer(refs, hyps) * 100
    per = [jiwer.cer(a, b) for a, b in zip(refs, hyps)]
    bad = sum(e > 0.5 for e in per)
    same = sum(r[f]["hyp"] == base[f]["hyp"] for f in files) if base else 0
    cer_vs_base = jiwer.cer([norm(base[f]["hyp"]) for f in files], hyps) * 100 if base else float("nan")
    key = "server_ms" if "server_ms" in r[files[0]] and r[files[0]]["server_ms"] is not None else "wall_ms"
    lat = sorted(r[f][key] for f in files)
    extra = ""
    if "tok_per_s" in r[files[0]]:
        extra = f" tok/s median {st.median(r[f]['tok_per_s'] for f in files):.0f}, enc {st.median(r[f]['enc_ms'] for f in files):.1f} ms"
    print(f"EVAL {name:16s} CER {cer:5.2f}%  clips with CER>50%: {bad:2d}  identical to bh_stock: {same:3d}/650  "
          f"diff vs bh_stock {cer_vs_base:4.2f}%  {key} mean {st.mean(lat):6.1f} p50 {lat[len(lat)//2]:6.1f} p95 {lat[int(len(lat)*0.95)]:6.1f}{extra}")

# paired comparison against bh_stock: per-clip edit counts and a bootstrap interval for the CER difference
import random
random.seed(0)


def edits(name):
    r = res[name]
    out = []
    for f, ref in zip(files, refs):
        o = jiwer.process_characters(ref, norm(r[f]["hyp"]))
        out.append(o.substitutions + o.deletions + o.insertions)
    return out


if base:
    e0, n_ref = edits("bh_stock"), [len(r) for r in refs]
    for name in res:
        if name == "bh_stock":
            continue
        e1 = edits(name)
        worse, better = sum(a > b for a, b in zip(e1, e0)), sum(a < b for a, b in zip(e1, e0))
        diffs = []
        for _ in range(2000):
            idx = [random.randrange(len(files)) for _ in files]
            n = sum(n_ref[i] for i in idx)
            diffs.append((sum(e1[i] for i in idx) - sum(e0[i] for i in idx)) / n * 100)
        diffs.sort()
        top = sorted(zip(e1, files), reverse=True)[:1]
        print(f"PAIR {name:16s} errors {sum(e1)} vs stock {sum(e0)}; clips worse {worse}, better {better}; "
              f"CER difference {(sum(e1)-sum(e0))/sum(n_ref)*100:+.2f} pt (95% interval {diffs[50]:+.2f} .. {diffs[1949]:+.2f}); "
              f"worst clip {top[0][1]} with {top[0][0]} errors")
