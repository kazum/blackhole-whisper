"""Clips where system B loses most edits against A (normalisation of eval_sets.py).
usage: python3 worst.py <ja|en> <set dir> <prefix> <tagA> <tagB> [n] [extra tags to show ...]"""
import json, sys, unicodedata, jiwer
lang, sdir, P, A, B = sys.argv[1:6]
n = int(sys.argv[6]) if len(sys.argv) > 6 else 10
extra = sys.argv[7:]
meta = {m["file"]: m for m in json.load(open(sdir + "/meta.json"))}
L = lambda t: {r["file"]: r for r in map(json.loads, open(f"/work/cer_debug/ho_{P}_{t}.jsonl"))}
R = {t: L(t) for t in [A, B] + extra}
if lang == "ja":
    def norm(s):
        s = unicodedata.normalize("NFKC", s or "").lower(); return "".join(x for x in s if unicodedata.category(x)[0] in "LN")
    units = list
else:
    from transformers import WhisperTokenizer
    _n = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo").normalize
    norm = lambda s: _n(s or ""); units = lambda s: s.split()
def ed(r, h):
    r, h = units(norm(r)), units(norm(h))
    if not r: return len(h)
    if not h: return len(r)
    o = jiwer.process_words(" ".join(r), " ".join(h)); return o.substitutions + o.deletions + o.insertions
d = sorted(((ed(meta[f]["ref"], R[B][f]["hyp"]) - ed(meta[f]["ref"], R[A][f]["hyp"]), f) for f in meta if f in R[A] and f in R[B]), reverse=True)
for k, f in d[:n]:
    print(f"{k:+d} {f} {meta[f]['dur_s']}s\n   REF  {meta[f]['ref'][:200]}")
    for t in [A, B] + extra:
        r = R[t].get(f, {})
        info = f" [fb {r.get('fallback')} rw {r.get('rewinds')} tok {r.get('tokens')}]" if "rewinds" in r else ""
        print(f"   {t:6s} {r.get('hyp', '-')[:200]}{info}")
