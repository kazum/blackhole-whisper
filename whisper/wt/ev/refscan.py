"""Scan every float32 reference with token ids: special ids >= 50257 other than end of text, Japanese single-character
tokens in English output, tokens outside the keep lists (minus generation suppression).

usage (container): python3 /work/wt/ev/refscan.py
"""
import collections, json, os
from transformers import WhisperTokenizer, GenerationConfig

tok = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo")
sup = set(GenerationConfig.from_pretrained("openai/whisper-large-v3-turbo").suppress_tokens or [])
G = {g: set(v) for g, v in json.load(open("/work/vocab_groups.json")).items()}
K = lambda n: set(json.load(open(f"/work/vocab/{n}.json"))) - sup
jp1 = set(json.load(open("/work/wt/ev/jp1_ids.json")))
D = "/work/cer_debug/"
EN = ["ho_en_ls_other_ref", "ho_en_ls_other2_ref", "ho_en_voxpopuli_ref", "ho_en_ami_ref", "ho_edge_en_ref"]
JA = ["ho_ja_jsut_ref", "ho_ja_cv8_ref", "ho_ja_reazon_ref", "ho_edge_ja_ref"]
lists_en = {n: K(n) for n in ("keep_en_100", "keep_en_script", "keep_en_script_nots")}
ja100 = K("keep_ja_100")
ja_rule = ja100 | G["ascii"] | G["accented_latin"]
lists_ja = {"keep_ja_100": ja100, "ja_rule(+all ascii+accented)": ja_rule}
print(f"JA_RULE keep_ja_100 {len(ja100)} columns after suppression ({-(-len(ja100)//32)} tiles); + all ascii + accented "
      f"{len(ja_rule)} ({-(-len(ja_rule)//32)} tiles); added {len(ja_rule - ja100)}: ascii {len((ja_rule - ja100) & G['ascii'])}, "
      f"accented {len((ja_rule - ja100) & G['accented_latin'])}")
dec = lambda t: tok.decode([t])


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def scan(name, rows, lists, lang):
    ntok = sum(len(r["ids"]) for r in rows)
    spec = collections.Counter(t for r in rows for t in r["ids"] if t >= 50257 and t != 50257)
    j1 = collections.Counter(t for r in rows for t in r["ids"] if t in jp1) if lang == "en" else None
    print(f"== {name}: {len(rows)} clips, {ntok} tokens; ids >= 50257 other than 50257: {dict(spec) or 0}"
          + (f"; Japanese single-character tokens: {sum(j1.values())} {[(dec(t), c) for t, c in j1.items()]}" if j1 is not None else ""))
    for ln, keep in lists.items():
        out = collections.Counter(t for r in rows for t in r["ids"] if t not in keep and t != 50257)
        clips = sum(any(t not in keep and t != 50257 for t in r["ids"]) for r in rows)
        print(f"   outside {ln}: {sum(out.values())} tokens in {clips} clips: " +
              ", ".join(f"{t}:{dec(t)!r}x{c}" for t, c in out.most_common(30)))


for n in EN:
    scan(n, load(D + n + ".jsonl"), lists_en, "en")
for n in JA:
    scan(n, load(D + n + ".jsonl"), lists_ja, "ja")
# FLEURS-ja float32 reference: text only -> re-tokenized (the model's own ids are not stored; BPE re-encoding usually,
# not always, gives the emitted ids)
rows = [dict(r, ids=tok.encode(r["hyp"], add_special_tokens=False)) for r in load("/work/cer/ref_fp32.jsonl")]
scan("cer/ref_fp32 (FLEURS-ja test, re-tokenized text)", rows, lists_ja, "ja")
rows = [r for r in load(D + "ho_en_voxpopuli_refts.jsonl")]
print(f"(ho_en_voxpopuli_refts: {len(rows)} clips decoded with return_timestamps=True - a diagnostic, not this decoding mode: "
      f"{sum(t >= 50365 for r in rows for t in r['ids'])} timestamp ids)")
