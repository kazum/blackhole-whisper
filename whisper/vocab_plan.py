"""Size of language-targeted vocabularies for Whisper large-v3(-turbo), from script classes + corpus counts.

usage (inside the container): python3 /work/vocab_plan.py [min_count ...]
Always kept: special tokens, every single-character token (so any text stays spellable), fragments of ja/en characters.
ja    = + all Japanese-script tokens + symbols + Latin (ASCII) tokens seen >= min_count times in the Japanese corpus
en    = + symbols + Latin tokens (ASCII, accented) seen >= min_count times in the English corpus
ja_en = union of both.   Writes /work/vocab/keep_<target>_<min_count>.json
"""
import json, sys
import numpy as np
from transformers import WhisperTokenizer

tok = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo")
V = len(tok)
G = json.load(open("/work/vocab_groups.json"))
cnt = {l: np.load(f"/work/vocab/counts_{l}.npy") for l in ("en", "ja")}
B8 = 40 * 1088 / 32
single = {i for g in ("ascii", "japanese", "symbols", "accented_latin") for i in G[g]
          if len(tok.convert_tokens_to_string([tok.convert_ids_to_tokens(i)]).strip()) <= 1}
base = set(G["special"]) | set(G["fragment_ja_en"]) | {i for i in single if i in set(G["ascii"]) | set(G["japanese"]) | set(G["symbols"])}
print(f"PLAN base set (special {len(G['special'])}, fragments {len(G['fragment_ja_en'])}, single characters): {len(base)} tokens")
print(f"PLAN corpus tokens: en {cnt['en'].sum()/1e6:.0f}M, ja {cnt['ja'].sum()/1e6:.0f}M; full vocabulary {V} tokens = {V*B8/1e6:.1f} MB at 8-bit")


def build(target, t):
    keep = set(base)
    if target in ("ja", "ja_en"):
        keep |= set(G["japanese"]) | set(G["symbols"]) | {i for i in G["ascii"] if cnt["ja"][i] >= t}
    if target in ("en", "ja_en"):
        keep |= set(G["symbols"]) | {i for g in ("ascii", "accented_latin") for i in G[g] if cnt["en"][i] >= t}
    return keep


for t in [int(a) for a in sys.argv[1:]] or [1, 10, 100, 1000, 10000]:
    for target in ("ja", "en", "ja_en"):
        keep = build(target, t)
        idx = np.fromiter(keep, dtype=np.int64)
        cov = {l: cnt[l][idx].sum() / cnt[l].sum() for l in ("ja", "en")}
        miss = " ".join(f"{l}: 1 in {1/(1-cov[l]):,.0f}" if cov[l] < 1 else f"{l}: none" for l in (("ja", "en") if target == "ja_en" else (target,)))
        print(f"PLAN min_count {t:6d}  {target:6s} keep {len(keep):6d} tokens ({100*len(keep)/V:4.1f}%) = {len(keep)*B8/1e6:5.1f} MB at 8-bit;  corpus tokens outside the set -> {miss}")
        json.dump(sorted(keep), open(f"/work/vocab/keep_{target}_{t}.json", "w"))
