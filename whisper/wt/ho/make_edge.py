"""Synthesise the edge-case clip sets /work/heldout/edge_ja and /work/heldout/edge_en from the held-out clips.
Deterministic (numpy seed 7). meta.json rows carry "case" and "src" (source set/file) besides the usual fields; "ref" is
the source's reference where one applies (cuts: the full clip's reference, for information only).

usage (container): python3 make_edge.py
"""
import json, os
import numpy as np
import soundfile as sf
import soxr

H = "/work/heldout/"
SR = 16000
rng = np.random.default_rng(7)


def load_set(name):
    return name, json.load(open(H + name + "/meta.json"))


def pick(setname, lo, hi, k, skip=0):
    _, meta = load_set(setname)
    ms = [m for m in meta if lo <= m["dur_s"] <= hi][skip:skip + k]
    return [(setname, m, sf.read(H + setname + "/" + m["file"], dtype="float32")[0]) for m in ms]


rms = lambda x: float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
SRC = {"ja": ("ja_reazon", "ja_cv8", "ja_jsut"), "en": ("en_voxpopuli", "en_ls_other", "en_ami")}
for lang, other in (("ja", "en"), ("en", "ja")):
    out = H + f"edge_{lang}"
    os.makedirs(out, exist_ok=True)
    meta, n = [], [0]

    def put(case, x, src=None, ref=""):
        x = np.clip(np.asarray(x, np.float32), -1.0, 1.0)
        fn = f"e{n[0]:03d}_{case}.wav"
        n[0] += 1
        sf.write(os.path.join(out, fn), x, SR, subtype="PCM_16")
        meta.append({"file": fn, "case": case, "src": src, "dur_s": round(len(x) / SR, 2), "sr": SR, "ref": ref, "ref_norm": ref})

    a, b, c = SRC[lang]
    sp = pick(a, 5, 12, 3) + pick(b, 5, 12, 2) + pick(c, 5, 12, 1)       # 6 speech clips of 5 - 12 s
    tag = lambda s: f"{s[0]}/{s[1]['file']}"
    put("normal", sp[0][2], tag(sp[0]), sp[0][1]["ref"])           # first clip = the pipeline's warm-up clip
    for L in (0.2, 0.5, 1.0):                                          # short cuts from 1.0 s into the clip
        for s in sp[:3]:
            put(f"cut{L}s", s[2][SR:SR + int(L * SR)], tag(s), s[1]["ref"])
    for L in (1, 10, 30):
        put(f"silence{L}s", np.zeros(L * SR), None)
    put("whitenoise10s_rms0.1", rng.standard_normal(10 * SR) * 0.1)
    put("whitenoise30s_rms0.1", rng.standard_normal(30 * SR) * 0.1)
    put("whitenoise10s_rms0.003", rng.standard_normal(10 * SR) * 0.003)
    for s in sp[:2]:
        put("lead20s_silence", np.concatenate([np.zeros(20 * SR, np.float32), s[2]]), tag(s), s[1]["ref"])
    for s in sp[:2]:
        put("scale0.01", s[2] * 0.01, tag(s), s[1]["ref"])
    for s in sp[:2]:
        put("scale20_clipped", s[2] * 20, tag(s), s[1]["ref"])
    for s in sp[:3]:
        noise = rng.standard_normal(len(s[2])).astype(np.float32)
        put("snr0db_white", s[2] + noise * (rms(s[2]) / rms(noise)), tag(s), s[1]["ref"])
    for s in sp[3:6]:                                                 # telephone band: 8 kHz and back
        y = soxr.resample(soxr.resample(s[2], SR, 8000, "HQ"), 8000, SR, "HQ")
        put("tel8k", y, tag(s), s[1]["ref"])
    # > 30 s: the longest clips of the language's three sets, paired in order (1st + 2nd, 3rd + 4th, ...), 3 pairs
    longs = sorted((s for st_ in (a, b, c) for s in pick(st_, 12, 30, 1000)), key=lambda s: -len(s[2]))[:6]
    for x, y in zip(longs[0::2], longs[1::2]):
        put("concat_gt30s", np.concatenate([x[2], y[2]]), tag(x) + "+" + tag(y), x[1]["ref"] + " || " + y[1]["ref"])
    # the first 30 s of the last concatenation, as a check of what the pipeline does with > 30 s input
    if meta[-1]["case"] == "concat_gt30s":
        z = sf.read(os.path.join(out, meta[-1]["file"]), dtype="float32")[0][:30 * SR]
        put("concat_first30s", z, meta[-1]["src"], "")
    oa, ob, oc = SRC[other]
    for s in pick(oa, 4, 15, 2) + pick(ob, 4, 15, 2) + pick(oc, 4, 15, 1):
        put(f"other_lang_{other}", s[2], tag(s), s[1]["ref"])
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), ensure_ascii=False, indent=0)
    print(f"DONE edge_{lang}: {len(meta)} clips: " + ", ".join(sorted({m['case'] for m in meta})), flush=True)
