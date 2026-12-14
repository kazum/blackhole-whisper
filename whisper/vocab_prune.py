"""Classify the Whisper vocabulary by script and build keep-lists for a Japanese + English deployment.

usage (inside the container): python3 /work/vocab_prune.py [out_dir]
A text token is kept when every character it contains is usable in Japanese or English text. Tokens that are
fragments of a multi-byte character are kept when the fragment can belong to such a character.
Special tokens (language, task, timestamps ...) are always kept.
"""
import collections, json, os, sys
from transformers import WhisperTokenizer

out_dir = sys.argv[1] if len(sys.argv) > 1 else "/work"
tok = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo")
V = len(tok)


def bytes_to_unicode():   # the GPT-2 byte <-> printable character table used by byte-level BPE vocabularies
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))


bd = {v: k for k, v in bytes_to_unicode().items()}
added = set(tok.added_tokens_decoder)


def is_jis_kanji(ch):
    try:
        ch.encode("euc_jis_2004")
        return True
    except UnicodeEncodeError:
        return False


def char_class(ch):
    o = ord(ch)
    if o < 0x80:
        return "ascii"
    if 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF:
        return "ja"                      # kana, Japanese punctuation, full-width / half-width forms
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF:
        return "ja" if is_jis_kanji(ch) else "cjk_other"   # kanji in JIS X 0213 vs Chinese-only forms
    if 0x2000 <= o <= 0x2BFF or 0xA0 <= o <= 0xBF or o in (0xD7, 0xF7) or 0x3200 <= o <= 0x33FF:
        return "symbol"                  # punctuation, currency, arrows, maths, enclosed/compat symbols
    if 0xC0 <= o <= 0x24F or 0x300 <= o <= 0x36F:
        return "latin_accent"
    return "other"


OK_LEAD = set([0xC2, 0xC3, 0xE2, 0xE3, 0xEF]) | set(range(0xE4, 0xEA))   # can start a ja/en/symbol character


def scan(b):
    """-> (set of classes of complete characters, fragment status: None | 'ok' | 'other')"""
    classes, frag, i = set(), None, 0
    while i < len(b):
        c = b[i]
        n = 1 if c < 0x80 else 2 if 0xC0 <= c < 0xE0 else 3 if 0xE0 <= c < 0xF0 else 4 if 0xF0 <= c < 0xF8 else 0
        if n and i + n <= len(b):
            try:
                classes.add(char_class(b[i:i + n].decode("utf-8")))
                i += n
                continue
            except UnicodeDecodeError:
                pass
        if n == 0:       # stray continuation byte: completes a character started by the previous token
            frag = frag or "ok"
            i += 1
        else:            # lead byte of a character that continues in the next token
            frag = "ok" if (c in OK_LEAD and frag != "other") else "other"
            i = len(b)
    return classes, frag


groups = collections.defaultdict(list)
for i in range(V):
    s = tok.convert_ids_to_tokens(i)
    if i in added or i in tok.all_special_ids:
        groups["special"].append(i)
        continue
    classes, frag = scan(bytes(bd[c] for c in s))
    if frag == "other" or "other" in classes:
        g = "other_script"
    elif "cjk_other" in classes:
        g = "chinese_only_kanji"
    elif "latin_accent" in classes:
        g = "accented_latin"
    elif "ja" in classes:
        g = "japanese"
    elif frag == "ok" and not classes - {"ascii", "symbol"}:
        g = "fragment_ja_en"
    elif "symbol" in classes:
        g = "symbols"
    else:
        g = "ascii"
    groups[g].append(i)

BYTES_PER_TOKEN_8BIT = 40 * 1088 / 32   # one column of a 1280-row matrix in 8-bit block float
for g in ("special", "ascii", "japanese", "symbols", "fragment_ja_en", "accented_latin", "chinese_only_kanji", "other_script"):
    ids = groups[g]
    ex = " ".join(repr(tok.convert_tokens_to_string([tok.convert_ids_to_tokens(i)])) for i in ids[len(ids)//2:len(ids)//2 + 6]) if g != "special" else ""
    print(f"VOCAB {g:20s} {len(ids):6d} tokens  {len(ids)*BYTES_PER_TOKEN_8BIT/1e6:5.1f} MB at 8-bit   e.g. {ex}")
keep = {"ja_en": sorted(sum((groups[g] for g in ("special", "ascii", "japanese", "symbols", "fragment_ja_en")), [])),
        "ja_en_accent": sorted(sum((groups[g] for g in ("special", "ascii", "japanese", "symbols", "fragment_ja_en", "accented_latin")), []))}
for k, ids in keep.items():
    print(f"KEEP {k:14s} {len(ids):6d} of {V} tokens ({100*len(ids)/V:.1f}%)  {len(ids)*BYTES_PER_TOKEN_8BIT/1e6:5.1f} MB at 8-bit "
          f"(full vocabulary {V*BYTES_PER_TOKEN_8BIT/1e6:.1f} MB)")
    json.dump(ids, open(os.path.join(out_dir, f"vocab_keep_{k}.json"), "w"))
json.dump({g: ids for g, ids in groups.items()}, open(os.path.join(out_dir, "vocab_groups.json"), "w"))
