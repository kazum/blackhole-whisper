"""Rule-based English keep lists (no frequency threshold), from /work/vocab_groups.json only (no transcript is read).

usage (container): python3 /work/wt/ev/keep_rule.py
Writes /work/vocab/keep_en_script.json      = vocab_plan.py's base set (specials, fragment_ja_en, single-character
                                              ascii / japanese / symbols tokens) + symbols + ALL ascii + ALL accented_latin
       /work/vocab/keep_en_script_nots.json = the same without the 1,501 timestamp tokens (<|0.00|> .. <|30.00|>, ids
                                              50365 ..) - the decoding mode here (prompt ends with <|notimestamps|>)
       /work/vocab/keep_en_full.json        = every token id (no pruning), for sizing only
and prints sizes per group, the base set's Japanese single characters, and columns after generation suppression.
"""
import json
from transformers import WhisperTokenizer, GenerationConfig

tok = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo")
gc = GenerationConfig.from_pretrained("openai/whisper-large-v3-turbo")
V = len(tok)
G = json.load(open("/work/vocab_groups.json"))
S = {g: set(v) for g, v in G.items()}
txt = lambda i: tok.convert_tokens_to_string([tok.convert_ids_to_tokens(i)])
# vocab_plan.py's definition of the base set, verbatim
single = {i for g in ("ascii", "japanese", "symbols", "accented_latin") for i in G[g] if len(txt(i).strip()) <= 1}
base = S["special"] | S["fragment_ja_en"] | {i for i in single if i in S["ascii"] | S["japanese"] | S["symbols"]}
jp1 = sorted(i for i in base if i in S["japanese"])
script = base | S["symbols"] | S["ascii"] | S["accented_latin"]
ts0 = tok.convert_tokens_to_ids("<|0.00|>")
ts = {i for i in S["special"] if i >= ts0}
nots = script - ts
full = set(range(V))
sup = set(gc.suppress_tokens or [])
old = set(json.load(open("/work/vocab/keep_en_100.json")))
print(f"GROUPS " + ", ".join(f"{g} {len(v)}" for g, v in G.items()) + f"; vocabulary {V}")
print(f"BASE {len(base)}: special {len(base & S['special'])}, fragment_ja_en {len(base & S['fragment_ja_en'])}, single-char ascii "
      f"{len(base & S['ascii'])}, japanese {len(jp1)}, symbols {len(base & S['symbols'])}")
print(f"JP1 japanese single-character tokens in base: {len(jp1)} (e.g. {' '.join(txt(i) for i in jp1[:30])})")
print(f"TS timestamp tokens: {len(ts)} ({min(ts)} .. {max(ts)}); specials other than timestamps: "
      f"{sorted(S['special'] - ts)[:5]} .. ({len(S['special'] - ts)})")
print(f"SUPPRESS generation_config.suppress_tokens: {len(sup)}")
for name, k in (("keep_en_100", old), ("keep_en_script", script), ("keep_en_script_nots", nots), ("keep_en_full", full)):
    cols = len(k - sup)
    print(f"LIST {name:20s} {len(k):6d} tokens; " + ", ".join(f"{g} {len(k & S[g])}" for g in G) +
          f"; after suppression {cols} -> {-(-cols // 32)} tile columns; vs keep_en_100 +{len(k - old)} -{len(old - k)}")
for name, k in (("keep_en_script", script), ("keep_en_script_nots", nots), ("keep_en_full", full)):
    json.dump(sorted(k), open(f"/work/vocab/{name}.json", "w"))
json.dump(jp1, open("/work/wt/ev/jp1_ids.json", "w"))
