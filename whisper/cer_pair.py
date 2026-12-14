"""Paired CER comparison of two result files in cer/ (same method as the PAIR lines of cer_eval.py).

usage (inside the container): python3 /work/cer_pair.py <name> <baseline name>     e.g. bh_sram_enc_ln32_fb v100_beam1
Per-clip edit counts against the FLEURS references; CER difference name - baseline with a 95% bootstrap interval
(2000 resamples of the clips, seed 0).
"""
import json, random, sys, unicodedata
import jiwer

meta = {m["file"]: m for m in json.load(open("/work/fleurs_ja/meta.json"))}
files = sorted(meta)


def norm(s):                                   # as cer_eval.py
    s = unicodedata.normalize("NFKC", s or "").lower()
    return "".join(c for c in s if unicodedata.category(c)[0] in ("L", "N"))


refs = [norm(meta[f]["ref"]) for f in files]


def edits(name):
    r = {x["file"]: x for x in map(json.loads, open(f"/work/cer/{name}.jsonl"))}
    out = []
    for f, ref in zip(files, refs):
        o = jiwer.process_characters(ref, norm(r[f]["hyp"]))
        out.append(o.substitutions + o.deletions + o.insertions)
    return out


name, base = sys.argv[1], sys.argv[2]
e1, e0, n_ref = edits(name), edits(base), [len(r) for r in refs]
random.seed(0)
diffs = []
for _ in range(2000):
    idx = [random.randrange(len(files)) for _ in files]
    n = sum(n_ref[i] for i in idx)
    diffs.append((sum(e1[i] for i in idx) - sum(e0[i] for i in idx)) / n * 100)
diffs.sort()
N = sum(n_ref)
print(f"PAIR {name} vs {base}: CER {sum(e1)/N*100:.2f}% vs {sum(e0)/N*100:.2f}%; errors {sum(e1)} vs {sum(e0)}; "
      f"clips worse {sum(a > b for a, b in zip(e1, e0))}, better {sum(a < b for a, b in zip(e1, e0))}; "
      f"difference {(sum(e1)-sum(e0))/N*100:+.2f} pt (95% interval {diffs[50]:+.2f} .. {diffs[1949]:+.2f})")
