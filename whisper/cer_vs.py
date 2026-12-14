"""CER of result files on the 648 FLEURS-ja clips without f0110/f0325, paired against a base file.
  python3 /work/cer_vs.py <base> <name> [name ...]     (names = files in cer/ without .jsonl)"""
import json, random, sys, unicodedata
import jiwer

D = "/work"
meta = {m["file"]: m for m in json.load(open(f"{D}/fleurs_ja/meta.json"))}
files = sorted(f for f in meta if f not in ("f0110.wav", "f0325.wav"))


def norm(s):
    s = unicodedata.normalize("NFKC", s or "").lower()
    return "".join(c for c in s if unicodedata.category(c)[0] in ("L", "N"))


refs = [norm(meta[f]["ref"]) for f in files]
load = lambda n: {r["file"]: r for r in map(json.loads, open(f"{D}/cer/{n}.jsonl"))}


def edits(r):
    out = []
    for f, ref in zip(files, refs):
        o = jiwer.process_characters(ref, norm(r[f]["hyp"]))
        out.append(o.substitutions + o.deletions + o.insertions)
    return out


base_name = sys.argv[1]
base = load(base_name)
e0, nref = edits(base), [len(r) for r in refs]
random.seed(0)
for name in [base_name] + sys.argv[2:]:
    r = load(name)
    e1 = edits(r)
    same = sum(r[f]["hyp"] == base[f]["hyp"] for f in files)
    worse, better = sum(a > b for a, b in zip(e1, e0)), sum(a < b for a, b in zip(e1, e0))
    diffs = []
    for _ in range(2000):
        idx = [random.randrange(len(files)) for _ in files]
        n = sum(nref[i] for i in idx)
        diffs.append((sum(e1[i] for i in idx) - sum(e0[i] for i in idx)) / n * 100)
    diffs.sort()
    enc = sorted(r[f]["enc_ms"] for f in files)
    wall = sorted(r[f]["wall_ms"] for f in files)
    print(f"CER {name:22s} {sum(e1)/sum(nref)*100:5.2f}%  identical to {base_name}: {same}/{len(files)}  worse {worse} better {better}  "
          f"diff {(sum(e1)-sum(e0))/sum(nref)*100:+.2f} pt ({diffs[50]:+.2f} .. {diffs[1949]:+.2f})  "
          f"enc_ms p50 {enc[len(enc)//2]:.1f}  wall p50 {wall[len(wall)//2]:.1f}")
