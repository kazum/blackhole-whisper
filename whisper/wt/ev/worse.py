"""Clips where keep_en_script (ev_s*) has more word errors than keep_en_100 (g14*) on FLEURS en train / test / dev."""
import json, jiwer
from transformers import WhisperTokenizer
n = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo").normalize
D = "/work/cer_debug/"
for suf, meta in (("", "fleurs_en"), ("_dev", "fleurs_en_dev"), ("_train", "fleurs_en_train")):
    M = {m["file"]: m for m in json.load(open(f"/work/{meta}/meta.json"))}
    A = {r["file"]: r for r in map(json.loads, open(f"{D}g14{suf}_en.jsonl"))}
    B = {r["file"]: r for r in map(json.loads, open(f"{D}ev_s{suf}_en.jsonl"))}
    key = "ref_norm" if "ref_norm" in next(iter(M.values())) else "ref"
    for f in sorted(A):
        r = n(M[f].get("ref") or M[f][key])
        e = lambda h: jiwer.process_words(r, n(h) or "<empty>")
        ea, eb = e(A[f]["hyp"]), e(B[f]["hyp"])
        sa, sb = [o.substitutions + o.deletions + o.insertions for o in (ea, eb)]
        if sb > sa:
            print(f"WORSE{suf} {f} +{sb - sa}\n  k100:   {A[f]['hyp'][:200]!r}\n  script: {B[f]['hyp'][:200]!r}")
