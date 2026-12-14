"""Held-out evaluation of one clip set: error rates (normalisation of /work/eval_sets.py), paired differences against
Blackhole v24 (clip bootstrap 4000x, 95 % interval, exact sign test), text identity v24 vs float32, classes of the clips
where they differ, fallback / rewind counts, wall medians, odd outputs, ids v24 vs v12. vNN: the pipeline state that ran.

usage (container): python3 ana.py <ja|en> <set dir> <prefix>     files: /work/cer_debug/ho_<prefix>_{v24,v24b,v12,ref,v100d,v100b1}.jsonl

wt/ev copy: env EV_MAIN=<tag> makes /work/cer_debug/ho_<prefix>_<tag>.jsonl the system under test in place of v24 (the
ho_<prefix>_k100.jsonl, else the original v24 file, is then loaded as "k100" for the paired comparison) and EV_KEEP=<keep list> its keep list for class (a).
Normalisation, bootstrap (seed 0, 4000x) and sign test are unchanged.
"""
import json, math, os, random, statistics as st, sys, unicodedata
import jiwer
from transformers import GenerationConfig

lang, sdir, P = sys.argv[1], sys.argv[2], sys.argv[3]
D = "/work/cer_debug/ho_"
meta = {m["file"]: m for m in json.load(open(os.path.join(sdir, "meta.json")))}
files = sorted(meta)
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


def load(tag):
    p = f"{D}{P}_{tag}.jsonl"
    if not os.path.exists(p):
        return None
    r = {}
    for l in open(p):
        if l.strip():
            x = json.loads(l); r[x["file"]] = x
    return r


def sign_p(w, b):
    n, k = w + b, max(w, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0


MAIN = os.environ.get("EV_MAIN", "v24")
_tags = ("v24", "v24b", "v12", "ref", "v100d", "v100b1") if MAIN == "v24" else (MAIN,) if os.environ.get("EV_NOREF") else (MAIN, "ref")   # EV_NOREF=1: all clips, no float32 reference
R = {t: load(t) for t in _tags}
if MAIN != "v24":
    R["k100"] = load("k100") or load("v24")     # keep_*_100: ho_<prefix>_k100.jsonl if present, else v24's (v25 = v24 ids)
    R = {("v24" if t == MAIN else t): r for t, r in R.items()}   # the code below calls the system under test "v24"

R = {t: r for t, r in R.items() if r is not None}
refs = {f: units(norm(meta[f]["ref"])) for f in files}
unit = "CER" if lang == "ja" else "WER"
print(f"== {P} ({lang}, {sdir}): {len(files)} clips, {sum(len(r) for r in refs.values())} reference units; files: "
      + ", ".join(f"{t} {len(r)}" for t, r in R.items()))

# error rates on the clips every system has (reference may cover a subset)
common = [f for f in files if all(f in r for r in R.values())]
E = {t: [edits(refs[f], units(norm(r[f]["hyp"]))) for f in common] for t, r in R.items()}
N = [len(refs[f]) for f in common]
pct = lambda e: sum(e) / sum(N) * 100
print(f"ERR on {len(common)} common clips ({sum(N)} units): " + "  ".join(f"{t} {pct(e):.2f}%" for t, e in E.items()))
if "v24" in E and len(R) > 1:
    random.seed(0)
    idxs = [[random.randrange(len(common)) for _ in common] for _ in range(4000)]
    pairs = [("v24", t) for t in E if t != "v24"] + [("ref", t) for t in ("v100d", "v100b1") if "ref" in E and t in E]
    for a_, t in pairs:
        e, e0 = E[a_], E[t]
        d = sorted((sum(e[i] for i in ix) - sum(e0[i] for i in ix)) / sum(N[i] for i in ix) * 100 for ix in idxs)
        w, b = sum(x > y for x, y in zip(e, e0)), sum(x < y for x, y in zip(e, e0))
        print(f"PAIR {a_} - {t:6s}: {pct(e):.2f}% - {pct(e0):.2f}% = {pct(e) - pct(e0):+.2f} pt (95% {d[100]:+.2f} .. {d[3899]:+.2f})  "
              f"{a_} worse on {w} clips, better on {b}, sign p {sign_p(w, b):.3f}")
# all clips, Blackhole only
if "v24" in R:
    ea = [edits(refs[f], units(norm(R["v24"][f]["hyp"]))) for f in files if f in R["v24"]]
    print(f"ERR v24 on all {len(ea)} clips: {sum(ea) / sum(len(refs[f]) for f in files if f in R['v24']) * 100:.2f}%")

# version chain
for a, b in (("v24", "v12"), ("v24", "v24b"), ("v12", "v24b"), ("v24", "k100")):
    if a in R and b in R:
        k = [f for f in files if f in R[a] and f in R[b]]
        diff = [f for f in k if R[a][f]["ids"] != R[b][f]["ids"]]
        print(f"IDS {a} vs {b}: identical on {len(k) - len(diff)}/{len(k)} clips" + (f"; differ: {diff[:20]}" if diff else ""))
        for f in diff[:10]:
            print(f"   DIFF {f}: {a}: {R[a][f]['hyp'][:150]!r}\n   {'':{len(f) + 8}}{b}: {R[b][f]['hyp'][:150]!r}")

# v24 vs float32 reference: identity and classification
if "v24" in R and "ref" in R:
    gc = GenerationConfig.from_pretrained("openai/whisper-large-v3-turbo")
    keep = set(json.load(open(os.environ.get("EV_KEEP", f"/work/vocab/keep_{lang}_100.json")))) - set(gc.suppress_tokens or [])
    k = [f for f in files if f in R["ref"] and f in R["v24"]]
    same_txt = [f for f in k if R["v24"][f]["hyp"] == R["ref"][f]["hyp"]]
    same_ids = [f for f in k if R["v24"][f]["ids"] == R["ref"][f]["ids"]]
    print(f"V24=REF text identical {len(same_txt)}/{len(k)}, ids identical {len(same_ids)}/{len(k)}")
    outside_tok = {f: [t for t in R["ref"][f]["ids"] if t not in keep and t != 50257] for f in k}
    n_out_tok = sum(len(v) for v in outside_tok.values()); n_tok = sum(len(R["ref"][f]["ids"]) for f in k)
    print(f"REF tokens outside the {lang} keep list (minus suppressed, {len(keep)} tokens): {n_out_tok} of {n_tok} reference tokens, "
          f"in {sum(bool(v) for v in outside_tok.values())} clips")
    cls = {"a_outside": [], "b_fallback": [], "c_other": []}
    both = 0
    for f in k:
        if R["v24"][f]["hyp"] == R["ref"][f]["hyp"]:
            continue
        r = R["v24"][f]
        fb = r.get("fallback", 0) > 0 or r.get("rewinds", 0) > 0 or r.get("early_stop") is not None
        if outside_tok[f]:
            cls["a_outside"].append(f); both += fb
        elif fb:
            cls["b_fallback"].append(f)
        else:
            cls["c_other"].append(f)
    print("CLASS of differing clips: " + ", ".join(f"{c} {len(v)}" for c, v in cls.items()) + f" (a with fallback/rewind as well: {both})")
    tok = {}
    for f in cls["a_outside"]:
        for t in outside_tok[f]:
            tok[t] = tok.get(t, 0) + 1
    from transformers import WhisperTokenizer
    tk = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo")
    print("   outside tokens (id: decoded x count): " + ", ".join(f"{t}:{tk.decode([t])!r}x{c}" for t, c in sorted(tok.items(), key=lambda x: -x[1])[:40]))
    # per class: edit difference v24 - ref
    ix = {f: j for j, f in enumerate(common)}
    for c, v in cls.items():
        vv = [f for f in v if f in ix]
        if vv and "ref" in E:
            dv = sum(E["v24"][ix[f]] - E["ref"][ix[f]] for f in vv)
            print(f"   {c}: {len(vv)} clips, v24 - ref edits {dv:+d} ({dv / sum(N) * 100:+.2f} pt of the set); worse {sum(E['v24'][ix[f]] > E['ref'][ix[f]] for f in vv)} better {sum(E['v24'][ix[f]] < E['ref'][ix[f]] for f in vv)}")
    json.dump({c: v for c, v in cls.items()}, open(f"/work/cer_debug/ho_{P}_classes.json" if MAIN == "v24" else f"/work/cer_debug/ev_ho_{P}_{MAIN}_classes.json", "w"))

# pipeline behaviour
if "v24" in R:
    rs = [R["v24"][f] for f in files if f in R["v24"]]
    trig = sum(r.get("fallback", 0) > 0 for r in rs); rew = sum(r.get("rewinds", 0) > 0 for r in rs); es = sum(r.get("early_stop") is not None for r in rs)
    print(f"PIPE v24: {len(rs)} clips; fallback triggered {trig} ({trig / len(rs) * 100:.1f}%), retries {sum(r.get('fallback', 0) for r in rs)}, "
          f"clips rewound {rew} ({rew / len(rs) * 100:.1f}%), rewinds {sum(r.get('rewinds', 0) for r in rs)}, early stops {es}; "
          f"wall p50 {st.median(r['wall_ms'] for r in rs):.1f} ms p95 {sorted(r['wall_ms'] for r in rs)[int(0.95 * len(rs))]:.1f} max {max(r['wall_ms'] for r in rs):.1f}; "
          f"tokens p50 {st.median(r['tokens'] for r in rs):.0f}, at the 224 limit {sum(r['tokens'] >= 224 for r in rs)}; empty {sum(not r['hyp'].strip() for r in rs)}")
for t in ("ref", "v100d", "v100b1"):
    if t in R:
        rs = [R[t][f] for f in files if f in R[t]]
        key = "server_ms" if rs[0].get("server_ms") is not None else "wall_ms"
        print(f"PIPE {t}: {len(rs)} clips; {key} p50 {st.median(r[key] for r in rs if r.get(key) is not None):.1f}; empty {sum(not r['hyp'].strip() for r in rs)}"
              + (f"; tokens >= 224: {sum(r['tokens'] >= 224 for r in rs)}" if "tokens" in rs[0] else ""))


def script_ok(s):
    """ja: no letter outside kana / kanji / Latin / full-width; en: no letter outside Latin"""
    for c in s:
        if unicodedata.category(c)[0] != "L":
            continue
        n = unicodedata.name(c, "")
        if lang == "en" and not n.startswith("LATIN"):
            return False
        if lang == "ja" and not (n.startswith(("LATIN", "HIRAGANA", "KATAKANA", "CJK", "FULLWIDTH", "HALFWIDTH")) or c in "ー々〆ヶ"):
            return False
    return True


for t, r in R.items():
    bad = [f for f in files if f in r and not script_ok(r[f]["hyp"])]
    if bad:
        print(f"ODD {t}: {len(bad)} outputs with letters outside the target script: " + "; ".join(f"{f}: {r[f]['hyp'][:60]!r}" for f in bad[:5]))
