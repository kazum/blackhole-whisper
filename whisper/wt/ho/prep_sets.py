"""Unpack held-out (non-FLEURS) clip sets from downloaded parquet shards into /work/heldout/<set>/ (16 kHz mono PCM_16
wav + meta.json in the format of fleurs_ja/meta.json).

Selection (fixed, documented): all rows of the listed shards in shard order, row order; keep rows with
0 < duration <= 30.0 s and a reference containing at least one letter or digit; draw N = 500 with
random.Random(20261214).sample over that list; the drawn rows are written in their original order.
Audio: decoded with soundfile, channels averaged, resampled to 16 kHz with soxr 'HQ' if needed, written as PCM_16.

usage (container, untrusted input: run with python3 -I): python3 -I prep_sets.py <set name> [N]
"""
import glob, io, json, os, random, sys, unicodedata
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr

R = "/work/heldout/raw/"
SETS = {   # name: (shard glob, text column, language)
    "ja_jsut": (R + "japanese-asr__ja_asr.jsut_basic5000/data/test-*.parquet", "transcription", "ja"),
    "ja_cv8": (R + "japanese-asr__ja_asr.common_voice_8_0/data/test-*.parquet", "transcription", "ja"),
    "ja_reazon": (R + "japanese-asr__ja_asr.reazonspeech_test/data/test-*.parquet", "transcription", "ja"),
    "en_ls_other": (R + "hf-audio__esb-datasets-test-only-sorted/librispeech/test.other-*.parquet", "text", "en"),
    "en_voxpopuli": (R + "hf-audio__esb-datasets-test-only-sorted/voxpopuli/test-*.parquet", "text", "en"),
    "en_ami": (R + "hf-audio__esb-datasets-test-only-sorted/ami/test-*.parquet", "text", "en"),
}
name = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 500
pat, tcol, lang = SETS[name]
shards = sorted(glob.glob(pat))
out = f"/work/heldout/{name}"
os.makedirs(out, exist_ok=True)
has_text = lambda s: any(unicodedata.category(c)[0] in ("L", "N") for c in (s or ""))

rows = []                                     # (shard index, row index, duration, reference, id)
for si, p in enumerate(shards):
    pf = pq.ParquetFile(p)
    cols = pf.schema_arrow.names
    t = pf.read(columns=[c for c in cols if c != "audio"])
    texts = t.column(tcol).to_pylist()
    ids = t.column("id").to_pylist() if "id" in cols else [None] * len(texts)
    lens = t.column("audio_length_s").to_pylist() if "audio_length_s" in cols else None
    if lens is None:                          # no length column: read the audio headers
        aud = pf.read(columns=["audio"]).column("audio").to_pylist()
        lens = []
        for a in aud:
            i = sf.info(io.BytesIO(a["bytes"]))
            lens.append(i.frames / i.samplerate)
        del aud
    for ri, (tx, d, idv) in enumerate(zip(texts, lens, ids)):
        if d and 0 < d <= 30.0 and has_text(tx):
            rows.append((si, ri, d, tx, idv))
    print(f"SHARD {os.path.basename(p)}: {len(texts)} rows, columns {cols}", flush=True)
print(f"ELIGIBLE {name}: {len(rows)} rows of <= 30 s with text", flush=True)
pick = sorted(random.Random(20261214).sample(range(len(rows)), min(N, len(rows))))
need = {}
for k in pick:
    need.setdefault(rows[k][0], []).append(k)
meta = [None] * len(pick)
pos = {k: j for j, k in enumerate(pick)}
srs = set()
for si, ks in need.items():
    pf = pq.ParquetFile(shards[si])
    aud = pf.read(columns=["audio"]).column("audio")
    for k in ks:
        _, ri, d, tx, idv = rows[k]
        a = aud[ri].as_py()
        x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        srs.add(sr)
        if sr != 16000:
            x = soxr.resample(x, sr, 16000, "HQ").astype(np.float32)
        j = pos[k]
        fn = f"h{j:04d}.wav"
        sf.write(os.path.join(out, fn), x, 16000, subtype="PCM_16")
        meta[j] = {"file": fn, "id": idv if idv is not None else f"{os.path.basename(shards[si])}:{ri}", "dur_s": round(len(x) / 16000, 2),
                   "sr": 16000, "src_sr": sr, "ref": tx, "ref_norm": tx}
    del aud
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), ensure_ascii=False, indent=0)
d = [m["dur_s"] for m in meta]
print(f"DONE {name}: {len(meta)} clips, total {sum(d)/60:.1f} min, min {min(d)} s, median {sorted(d)[len(d)//2]} s, max {max(d)} s, "
      f"source rates {sorted(srs)}", flush=True)
print("SAMPLE", meta[0]["ref"][:100], flush=True)
