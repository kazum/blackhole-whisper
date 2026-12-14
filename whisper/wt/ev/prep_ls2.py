"""A second, disjoint LibriSpeech test-other sample -> /work/heldout/en_ls_other2/ (format of wt/ho/prep_sets.py).

Selection: the same eligible rows as wt/ho/prep_sets.py en_ls_other (shard order, row order, 0 < duration <= 30 s, a
reference with a letter or digit); remove the 500 rows that prep_sets.py drew (random.Random(20261214).sample) and,
as a second guard, every row whose id is in /work/heldout/en_ls_other/meta.json; draw N = 500 from the rest with
random.Random(20261215).sample; written in their original order. Audio as prep_sets.py.

usage (container, untrusted input: python3 -I): python3 -I /work/wt/ev/prep_ls2.py
"""
import glob, io, json, os, random, unicodedata
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr

pat = "/work/heldout/raw/hf-audio__esb-datasets-test-only-sorted/librispeech/test.other-*.parquet"
out, N = "/work/heldout/en_ls_other2", 500
shards = sorted(glob.glob(pat))
has_text = lambda s: any(unicodedata.category(c)[0] in ("L", "N") for c in (s or ""))
rows = []
for si, p in enumerate(shards):
    pf = pq.ParquetFile(p)
    cols = pf.schema_arrow.names
    t = pf.read(columns=[c for c in cols if c != "audio"])
    texts = t.column("text").to_pylist()
    ids = t.column("id").to_pylist()
    lens = t.column("audio_length_s").to_pylist() if "audio_length_s" in cols else None
    if lens is None:
        aud = pf.read(columns=["audio"]).column("audio").to_pylist()
        lens = [sf.info(io.BytesIO(a["bytes"])).frames / sf.info(io.BytesIO(a["bytes"])).samplerate for a in aud]
        del aud
    for ri, (tx, d, idv) in enumerate(zip(texts, lens, ids)):
        if d and 0 < d <= 30.0 and has_text(tx):
            rows.append((si, ri, d, tx, idv))
print(f"ELIGIBLE {len(rows)}", flush=True)
first = set(random.Random(20261214).sample(range(len(rows)), min(500, len(rows))))
used_ids = {m["id"] for m in json.load(open("/work/heldout/en_ls_other/meta.json"))}
assert {rows[k][4] for k in first} == used_ids, "the first draw does not reproduce en_ls_other"
rest = [k for k in range(len(rows)) if k not in first and rows[k][4] not in used_ids]
print(f"REST {len(rest)} rows after removing the first draw", flush=True)
pick = sorted(random.Random(20261215).sample(rest, N))
assert not ({rows[k][4] for k in pick} & used_ids)
os.makedirs(out, exist_ok=True)
meta, srs = [None] * len(pick), set()
pos = {k: j for j, k in enumerate(pick)}
need = {}
for k in pick:
    need.setdefault(rows[k][0], []).append(k)
for si, ks in need.items():
    aud = pq.ParquetFile(shards[si]).read(columns=["audio"]).column("audio")
    for k in ks:
        _, ri, d, tx, idv = rows[k]
        x, sr = sf.read(io.BytesIO(aud[ri].as_py()["bytes"]), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        srs.add(sr)
        if sr != 16000:
            x = soxr.resample(x, sr, 16000, "HQ").astype(np.float32)
        j = pos[k]
        fn = f"h{j:04d}.wav"
        sf.write(os.path.join(out, fn), x, 16000, subtype="PCM_16")
        meta[j] = {"file": fn, "id": idv, "dur_s": round(len(x) / 16000, 2), "sr": 16000, "src_sr": sr, "ref": tx, "ref_norm": tx}
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), ensure_ascii=False, indent=0)
d = [m["dur_s"] for m in meta]
print(f"DONE en_ls_other2: {len(meta)} clips, total {sum(d)/60:.1f} min, median {sorted(d)[len(d)//2]} s, max {max(d)} s, rates {sorted(srs)}", flush=True)
