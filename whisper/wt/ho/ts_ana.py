"""Timestamp-mode float32 (ho_<set>_ts.jsonl) against no-timestamp float32 (_ref), the V100 (_v100d, _v100b1) and v24;
scoring as ana.py (normalisation of eval_sets.py, clip bootstrap 4000x, exact sign test), on the clips every file has.
usage (container): python3 ts_ana.py <ja|en> <set>   (v24: the pipeline state that ran)"""
import json, math, os, random, statistics as st, sys, unicodedata
import numpy as np
import jiwer

lang, P = sys.argv[1], sys.argv[2]
meta = {m["file"]: m for m in json.load(open(f"/work/heldout/{P}/meta.json"))}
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
    if not ref:
        return len(hyp)
    o = jiwer.process_words(" ".join(ref), " ".join(hyp)) if hyp else None
    return (o.substitutions + o.deletions + o.insertions) if o else len(ref)


def sign_p(w, b):
    n, k = w + b, max(w, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0


L = lambda t: {r["file"]: r for r in map(json.loads, open(f"/work/cer_debug/ho_{P}_{t}.jsonl"))}
R = {t: L(t) for t in ("ref", "ts", "v100d", "v100b1", "v24")}
files = [f for f in sorted(meta) if all(f in r for r in R.values())]
refs = {f: units(norm(meta[f]["ref"])) for f in files}
N = [len(refs[f]) for f in files]
E = {t: [edits(refs[f], units(norm(R[t][f]["hyp"]))) for f in files] for t in R}
pct = lambda e: sum(e) / sum(N) * 100
unit = "CER" if lang == "ja" else "WER"
print(f"== {P}: {len(files)} clips, {sum(N)} reference units; {unit}: " + "  ".join(f"{t} {pct(e):.2f}%" for t, e in E.items()))
random.seed(0)
idxs = [[random.randrange(len(files)) for _ in files] for _ in range(4000)]
for a, b in (("ts", "ref"), ("ts", "v100d"), ("ts", "v100b1"), ("ref", "v100d"), ("ref", "v100b1")):
    e, e0 = E[a], E[b]
    d = sorted((sum(e[i] for i in ix) - sum(e0[i] for i in ix)) / sum(N[i] for i in ix) * 100 for ix in idxs)
    w, bb = sum(x > y for x, y in zip(e, e0)), sum(x < y for x, y in zip(e, e0))
    print(f"PAIR {a:4s} - {b:6s}: {pct(e) - pct(e0):+.2f} pt (95% {d[100]:+.2f} .. {d[3899]:+.2f})  {a} worse on {w}, better on {bb}, sign p {sign_p(w, bb):.3f}")
chg = [f for f in files if R["ts"][f]["hyp"].strip() != R["ref"][f]["hyp"].strip()]
chg_n = [f for f in files if norm(R["ts"][f]["hyp"]) != norm(R["ref"][f]["hyp"])]
print(f"CHANGE ts vs no-ts text: {len(chg)}/{len(files)} clips (after normalisation {len(chg_n)})")
gap0, gap1 = pct(E["ref"]) - pct(E["v100d"]), pct(E["ts"]) - pct(E["v100d"])
print(f"GAP to V100 default: no-ts {gap0:+.2f} pt -> ts {gap1:+.2f} pt" + (f" (share closed {(gap0 - gap1) / gap0 * 100:.0f}%)" if abs(gap0) > 1e-9 else ""))
# remaining worst clips ts vs V100 default
d = sorted(((E["ts"][j] - E["v100d"][j], files[j]) for j in range(len(files))), reverse=True)
print("WORST ts vs v100d (edits ts - v100d):")
for k, f in d[:5]:
    print(f"   {k:+d} {f} {meta[f]['dur_s']}s REF {meta[f]['ref'][:90]!r}\n        ts    {R['ts'][f]['hyp'][:90]!r}\n        v100d {R['v100d'][f]['hyp'][:90]!r}")
# output length relative to the reference (speech the references leave out?) and the stock closing phrases
for t in ("ref", "ts", "v100d", "v100b1"):
    ratio = [len(units(norm(R[t][f]["hyp"]))) / max(1, len(refs[f])) for f in files]
    phr = sum(("ご視聴" in R[t][f]["hyp"]) or ("Thank you." == R[t][f]["hyp"].strip()) for f in files)
    print(f"LEN {t:6s}: hyp/ref length median {st.median(ratio):.2f}, clips with hyp > 1.3 x ref {sum(r > 1.3 for r in ratio)}, "
          f"'ご視聴…' or bare 'Thank you.' outputs {phr}")
# timestamp tokens
ts = [R["ts"][f] for f in files]
nts = [r["n_ts"] for r in ts]
first = [r["ids"][0] if r["ids"] else None for r in ts]
segs = [r["n_ts"] // 2 for r in ts]
print(f"TS tokens per clip: mean {np.mean(nts):.2f} median {st.median(nts)} max {max(nts)}; of all generated tokens {sum(nts) / sum(r['tokens'] for r in ts) * 100:.1f}% "
      f"(no-ts tokens mean {np.mean([R['ref'][f]['tokens'] for f in files]):.1f}, ts tokens mean {np.mean([r['tokens'] for r in ts]):.1f}); "
      f"one segment (2 timestamp tokens) {sum(s == 1 for s in segs)}/{len(ts)}, several {sum(s > 1 for s in segs)}, odd count {sum(n % 2 for n in nts)}, "
      f"none {sum(n == 0 for n in nts)}; first token <|0.00|> {sum(x == 50365 for x in first)}/{len(ts)}, other first tokens {sorted(set(x for x in first if x != 50365))[:10]}")
# no-speech probability / average log-probability (VoxPopuli diag run)
if "nospeech" in ts[0]:
    ty = [f for f in files if R["ref"][f]["hyp"].strip() == "Thank you."]
    ot = [f for f in files if f not in ty]
    q = lambda v: "min {:.3g} q1 {:.3g} median {:.3g} q3 {:.3g} max {:.3g}".format(*np.percentile(v, [0, 25, 50, 75, 100]))
    for k in ("nospeech", "avg_lp"):
        print(f"DIAG {k}: 'Thank you.' clips ({len(ty)}): {q([R['ts'][f][k] for f in ty])}\n      {'':{len(k)}}  other clips ({len(ot)}): {q([R['ts'][f][k] for f in ot])}")
    for f in ty:
        print(f"   {f} nospeech {R['ts'][f]['nospeech']:.3g} avg_lp {R['ts'][f]['avg_lp']:.3f} ts-mode: {R['ts'][f]['hyp'][:50]!r}")
    thr = max(R["ts"][f]["avg_lp"] for f in ty)
    print(f"DIAG avg_lp <= {thr:.3f} (flags all {len(ty)}): also flags {sum(R['ts'][f]['avg_lp'] <= thr for f in ot)} of {len(ot)} other clips; "
          f"openai rule (nospeech > 0.6 and avg_lp < -1): {sum(R['ts'][f]['nospeech'] > 0.6 and R['ts'][f]['avg_lp'] < -1 for f in ty)} of the {len(ty)}, "
          f"{sum(R['ts'][f]['nospeech'] > 0.6 and R['ts'][f]['avg_lp'] < -1 for f in ot)} others; avg_lp < -1 alone: {sum(R['ts'][f]['avg_lp'] < -1 for f in ty)} / {sum(R['ts'][f]['avg_lp'] < -1 for f in ot)}")
