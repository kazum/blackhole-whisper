"""Pooled paired comparison of the fc1 variants over FLEURS test + validation + train (file names below, in cer_debug/):
error-rate difference to fast8, clip bootstrap, exact sign test. usage (in the container): python3 /work/eval_pooled.py ja|en"""
import json, math, os, random, sys, unicodedata
import jiwer
lang = sys.argv[1]
SETS = [("", "k0", {"hifi2": "k1", "hifi3": "aa_k3", "ln2": "g", "swap": "t", "vp": "v", "lnp": "q", "lnp2": "q2", "lnp3": "q3", "dc": "dc", "an": "an"}),
        ("_dev", "dev_fast8", {"hifi2": "dev_fast8k", "hifi3": "dev_fast8k_fc1k_hifi3", "ln2": "g_dev", "swap": "t_dev", "vp": "v_dev",
                               "lnp": "q_dev", "lnp2": "q2_dev", "lnp3": "q3_dev", "dc": "dc_dev", "an": "an_dev"}),
        ("_train", "tr_fast8", {"hifi2": "tr_fast8k", "hifi3": "tr_fast8k_fc1k_hifi3", "ln2": "g_train", "swap": "t_train", "vp": "v_train",
                                "lnp": "q_train", "lnp2": "q2_train", "lnp3": "q3_train", "dc": "dc_train", "an": "an_train"})]
# direct comparisons: (variant, its predecessor). lnp / lnp2 = decoder option lnp=1 / lnp=hifi2 (layer-norm statistics from
# per-core partial sums) on top of vp, the partial sums copied into a tile by the data movement kernel (first version);
# lnp3 = lnp=hifi2 as it is now (the tag slots read as tiles, default)
# dc = encoder option dc=1 (residual stream without its mean over the model dimension) on top of lnp3; an = dc + the
# encoder's "add + layer norm" pairs as our own program (enc_addnorm.py)
PAIRS = [("swap", "hifi3"), ("vp", "swap"), ("lnp", "vp"), ("lnp2", "vp"), ("lnp3", "vp"), ("lnp3", "lnp2"), ("dc", "lnp3"), ("an", "lnp3"), ("an", "dc")]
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
n_ref, e0, E = [], [], {"hifi2": [], "hifi3": [], "ln2": [], "swap": [], "vp": [], "lnp": [], "lnp2": [], "lnp3": [], "dc": [], "an": []}
for suf, b, others in SETS:
    meta = {m["file"]: m for m in json.load(open(f"/work/fleurs_{lang}{suf}/meta.json"))}
    files = sorted(meta); refs = [units(norm(meta[f]["ref"])) for f in files]
    n_ref += [len(r) for r in refs]
    B = load(f"/work/cer_debug/{b}_{lang}.jsonl")
    e0 += [edits(r, units(norm(B[f]["hyp"]))) for f, r in zip(files, refs)]
    for k, p in others.items():
        if not os.path.exists(f"/work/cer_debug/{p}_{lang}.jsonl"):
            E[k] = None
        if E[k] is None:
            continue
        R = load(f"/work/cer_debug/{p}_{lang}.jsonl")
        E[k] += [edits(r, units(norm(R[f]["hyp"]))) for f, r in zip(files, refs)]
N = len(n_ref); random.seed(0)
print(f"POOLED {lang}: {N} clips, {sum(n_ref)} reference units, fast8 {sum(e0)/sum(n_ref)*100:.3f}%")
def sign_p(w, b):
    n, k = w + b, max(w, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)
for k, e in E.items():
    if e is None:
        continue
    worse, better = sum(a > b for a, b in zip(e, e0)), sum(a < b for a, b in zip(e, e0))
    d = []
    for _ in range(4000):
        idx = [random.randrange(N) for _ in range(N)]
        d.append((sum(e[i] for i in idx) - sum(e0[i] for i in idx)) / sum(n_ref[i] for i in idx) * 100)
    d.sort()
    print(f"POOLED {k:6s} {sum(e)/sum(n_ref)*100:.3f}%  diff {(sum(e)-sum(e0))/sum(n_ref)*100:+.3f} pt ({d[100]:+.3f} .. {d[3899]:+.3f})  "
          f"edits {sum(e)-sum(e0):+d}  worse {worse} better {better}  sign test p {sign_p(worse, better):.3f}  bootstrap P(diff<=0) {sum(x <= 0 for x in d)/len(d):.3f}")

# a variant against its predecessor
for ka, kb in PAIRS:
    if not E[ka] or not E[kb]:
        continue
    e, eb = E[ka], E[kb]
    worse, better = sum(a > b for a, b in zip(e, eb)), sum(a < b for a, b in zip(e, eb))
    d = []
    for _ in range(4000):
        idx = [random.randrange(N) for _ in range(N)]
        d.append((sum(e[i] for i in idx) - sum(eb[i] for i in idx)) / sum(n_ref[i] for i in idx) * 100)
    d.sort()
    print(f"POOLED {ka} vs {kb}: diff {(sum(e)-sum(eb))/sum(n_ref)*100:+.3f} pt ({d[100]:+.3f} .. {d[3899]:+.3f})  worse {worse} better {better}  "
          f"sign test p {sign_p(worse, better):.3f}")
