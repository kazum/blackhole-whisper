"""Error rate of result files against the FLEURS references, with a paired comparison against a baseline file.

usage (inside the container): python3 /work/eval_sets.py ja|en <baseline.jsonl> <result.jsonl> [...]
ja: character error rate after NFKC, dropping punctuation and spaces.
en: word error rate after Whisper's English text normaliser.
"""
import json, os, random, statistics as st, sys, unicodedata
import jiwer

lang, base_path, paths = sys.argv[1], sys.argv[2], sys.argv[2:]
meta = {m["file"]: m for m in json.load(open(os.environ.get("EVAL_META") or f"/work/fleurs_{lang}/meta.json"))}   # EVAL_META: another clip set
files = sorted(meta)
if lang == "ja":
    def norm(s):
        s = unicodedata.normalize("NFKC", s or "").lower()
        return "".join(c for c in s if unicodedata.category(c)[0] in ("L", "N"))
    units = lambda s: list(s)
    unit_name = "CER"
else:
    from transformers import WhisperTokenizer
    _n = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo").normalize
    norm = lambda s: _n(s or "")
    units = lambda s: s.split()
    unit_name = "WER"


def edits(ref, hyp):
    if not ref:
        return len(hyp)
    o = jiwer.process_words(" ".join(ref), " ".join(hyp)) if ref and hyp else None
    return (o.substitutions + o.deletions + o.insertions) if o else len(ref)


refs = [units(norm(meta[f]["ref"])) for f in files]
n_ref = [len(r) for r in refs]
load = lambda p: {r["file"]: r for r in map(json.loads, open(p))}
base = load(base_path)
e0 = None
random.seed(0)
print(f"EVAL {lang}: {len(files)} clips, {sum(n_ref)} reference {'characters' if lang == 'ja' else 'words'}; baseline {os.path.basename(base_path)}")
for p in paths:
    r = load(p)
    e = [edits(ref, units(norm(r[f]["hyp"]))) for f, ref in zip(files, refs)]
    if e0 is None:
        e0 = e
    same = sum(r[f]["hyp"] == base[f]["hyp"] for f in files)
    worse, better = sum(a > b for a, b in zip(e, e0)), sum(a < b for a, b in zip(e, e0))
    d = []
    for _ in range(2000):
        idx = [random.randrange(len(files)) for _ in files]
        d.append((sum(e[i] for i in idx) - sum(e0[i] for i in idx)) / sum(n_ref[i] for i in idx) * 100)
    d.sort()
    key = "server_ms" if r[files[0]].get("server_ms") is not None else "wall_ms"
    lat = sorted(r[f][key] for f in files)
    runaway = sum((r[f].get("tokens") or 0) > 400 for f in files)
    print(f"EVAL {os.path.basename(p)[:-6]:22s} {unit_name} {sum(e)/sum(n_ref)*100:5.2f}%  same text as baseline {same:3d}/{len(files)}  worse {worse:3d} better {better:3d}  "
          f"diff {(sum(e)-sum(e0))/sum(n_ref)*100:+.2f} pt ({d[50]:+.2f} .. {d[1949]:+.2f})  runaway {runaway}  {key} mean {st.mean(lat):6.1f} p50 {lat[len(lat)//2]:6.1f}")
