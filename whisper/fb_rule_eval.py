"""Offline choice of the early-stop rule for the repetition fallback (no device).

usage (inside the container): HF_HUB_OFFLINE=1 python3 /work/fb_rule_eval.py
Every cer/*.jsonl with an `ids` field gives token sequences. A sequence "passes" when the compression ratio of its
final text is <= 2.4 (openai-whisper's test); runaways are the ones that do not. For each candidate rule: number of
passing sequences on which it fires (must be 0) and the token count at which it catches each runaway.
  A(N, k): compression ratio of the text so far > 2.4, checked when t >= N and t % k == 0 (t = tokens out)
  B(p, r): the last p tokens repeated r times back to back (some p <= P), checked after every token
"""
import glob, json, os, zlib
from transformers import WhisperProcessor

proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo")
EOS = 50257


def cr(text):
    b = text.encode("utf-8")
    return len(b) / len(zlib.compress(b)) if b else 0.0


def loop_rule(ids, p_max, r):
    """first t at which ids[:t] ends in r back-to-back copies of a p-gram, p <= p_max (None if never)"""
    for t in range(1, len(ids) + 1):
        for p in range(1, p_max + 1):
            if t < p * r:
                continue
            g = ids[t - p:t]
            if all(ids[t - p * (j + 1):t - p * j] == g for j in range(1, r)):
                return t
    return None


seqs = []
for path in sorted(glob.glob("/work/cer/*.jsonl")):
    for row in map(json.loads, open(path)):
        if "ids" in row:
            ids = [t for t in row["ids"] if t != EOS]
            seqs.append((os.path.basename(path)[:-6], row["file"], ids, cr(row["hyp"])))
good = [s for s in seqs if s[3] <= 2.4]
bad = [s for s in seqs if s[3] > 2.4]
print(f"{len(seqs)} sequences from {len({s[0] for s in seqs})} files: {len(good)} pass (max cr {max(s[3] for s in good):.2f}), "
      f"{len(bad)} runaways {[(s[0], s[1]) for s in bad]}")
# distinct sequences only for the text-so-far computations (many files agree)
uniq = {tuple(s[2]) for s in good}
print(f"{len(uniq)} distinct passing sequences, longest {max(map(len, uniq))} tokens")


def rule_a(ids, n, k):
    for t in range(n, len(ids) + 1):
        if t % k == 0 and cr(proc.decode(list(ids[:t]), skip_special_tokens=True)) > 2.4:
            return t
    return None


# max compression ratio of any prefix of a passing sequence, from length N on
pref = {}
for ids in uniq:
    for t in range(1, len(ids) + 1):
        c = cr(proc.decode(list(ids[:t]), skip_special_tokens=True))
        pref[t] = max(pref.get(t, 0.0), c)
print("max cr of passing prefixes by length t:", {t: round(pref[t], 2) for t in sorted(pref) if t in (4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128)})
print("\nrule A: cr(text so far) > 2.4 at t >= N, every k tokens")
for n in (8, 12, 16, 20, 24, 32, 48):
    for k in (1, 4, 8):
        fp = sum(rule_a(ids, n, k) is not None for ids in uniq)
        caught = [rule_a(s[2], n, k) for s in bad]
        print(f"  A(N={n:2d}, k={k}): false positives {fp} / {len(uniq)} distinct passing; runaways caught at {sorted(set(caught))}")

print("\nrule B: last p-gram (p <= P) repeated r times back to back")
# for each p, the most back-to-back copies of any p-gram ending anywhere in a passing sequence
mx = {}
for ids in uniq:
    ids = list(ids)
    for p in range(1, 11):
        for t in range(p, len(ids) + 1):
            g, r = ids[t - p:t], 1
            while t - p * (r + 1) >= 0 and ids[t - p * (r + 1):t - p * r] == g:
                r += 1
            mx[p] = max(mx.get(p, 0), r)
print("  most back-to-back copies in passing sequences, by p:", mx)
for p_max in (2, 4, 10):
    for r in (3, 4, 5, 6, 8):
        fp = sum(loop_rule(list(ids), p_max, r) is not None for ids in uniq)
        caught = [loop_rule(s[2], p_max, r) for s in bad]
        print(f"  B(P={p_max:2d}, r={r}): false positives {fp} / {len(uniq)}; runaways caught at {sorted(set(caught))}")
