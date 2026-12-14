"""Generic pooled paired comparison of result files by prefix (statistics and normalisation as in eval_pooled.py).
usage (in the container): python3 /work/eval_pair.py ja|en <prefix A> <prefix B> [<prefix C> ...]
files: /work/cer_debug/{prefix}{suf}_{lang}.jsonl, suf in "", "_dev", "_train"; A is the baseline, every other prefix vs A."""
import json, math, os, random, sys, unicodedata
import jiwer
if len(sys.argv) < 4 or sys.argv[1] not in ("ja", "en"):
    sys.exit(__doc__)
lang, P = sys.argv[1], sys.argv[2:]
A, others = P[0], P[1:]
if lang == "ja":
    def norm(s):
        s = unicodedata.normalize("NFKC", s or "").lower()
        return "".join(c for c in s if unicodedata.category(c)[0] in ("L", "N"))
    units = lambda s: list(s)
else:
    from transformers import WhisperTokenizer
    _n = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo").normalize
    norm = lambda s: _n(s or ""); units = lambda s: s.split()
def edits(ref, hyp):
    if not ref: return len(hyp)
    o = jiwer.process_words(" ".join(ref), " ".join(hyp)) if hyp else None
    return (o.substitutions + o.deletions + o.insertions) if o else len(ref)
load = lambda p: {r["file"]: r for r in map(json.loads, open(p))}
def sign_p(w, b):
    n, k = w + b, max(w, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)
path = lambda p, suf: f"/work/cer_debug/{p}{suf}_{lang}.jsonl"
pct = lambda e, n: sum(e) / sum(n) * 100
print(f"PAIR {lang}: baseline {A}, compared: {' '.join(others)}")
n_ref, E, IDS = [], {p: [] for p in P}, {p: [] for p in P}
for suf, name in (("", "test"), ("_dev", "dev"), ("_train", "train")):
    missing = [p for p in P if not os.path.exists(path(p, suf))]
    if missing:
        print(f"PAIR {name:5s}: missing {', '.join(path(p, suf) for p in missing)} -> set skipped")
        continue
    meta = {m["file"]: m for m in json.load(open(f"/work/fleurs_{lang}{suf}/meta.json"))}
    files = sorted(meta); refs = [units(norm(meta[f]["ref"])) for f in files]
    ns = [len(r) for r in refs]; n_ref += ns
    line = f"PAIR {name:5s}: {len(files)} clips"
    for p in P:
        R = load(path(p, suf))
        es = [edits(r, units(norm(R[f]["hyp"]))) for f, r in zip(files, refs)]
        E[p] += es; IDS[p] += [R[f].get("ids") for f in files]
        line += f"  {p} {pct(es, ns):.3f}%"
    print(line)
N = len(n_ref)
if not N:
    sys.exit("PAIR: no set exists for all prefixes")
print(f"PAIR pooled: {N} clips, {sum(n_ref)} reference units  " + "  ".join(f"{p} {pct(E[p], n_ref):.3f}%" for p in P))
random.seed(0)
e0 = E[A]
for X in others:
    e = E[X]
    worse, better = sum(a > b for a, b in zip(e, e0)), sum(a < b for a, b in zip(e, e0))
    d = []
    for _ in range(4000):
        idx = [random.randrange(N) for _ in range(N)]
        d.append((sum(e[i] for i in idx) - sum(e0[i] for i in idx)) / sum(n_ref[i] for i in idx) * 100)
    d.sort()
    same = sum(a is not None and a == b for a, b in zip(IDS[X], IDS[A]))
    print(f"PAIR {X} vs {A}: {pct(e, n_ref):.3f}% vs {pct(e0, n_ref):.3f}%  diff {(sum(e)-sum(e0))/sum(n_ref)*100:+.3f} pt "
          f"({d[100]:+.3f} .. {d[3899]:+.3f})  edits {sum(e)-sum(e0):+d}  worse {worse} better {better}  "
          f"sign test p {sign_p(worse, better):.3f}  identical ids {same}/{N}")
