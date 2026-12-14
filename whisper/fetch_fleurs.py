"""Download a public FLEURS split and unpack it (wav files + meta.json).

usage (inside the container): python3 /work/fetch_fleurs.py [ja_jp|en_us] [out_dir] [test|validation|train]
"""
import io, json, os, sys
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

LANG = sys.argv[1] if len(sys.argv) > 1 else "ja_jp"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/work/fleurs_ja"
os.makedirs(OUT, exist_ok=True)
SPLIT = sys.argv[3] if len(sys.argv) > 3 else "test"
import pyarrow as pa
parts = []
for k in range(64):                      # a split may come in several shards
    try:
        parts.append(pq.read_table(hf_hub_download("google/fleurs", f"{LANG}/{SPLIT}/{k:04d}.parquet", repo_type="dataset",
                                                   revision="refs/convert/parquet", local_dir=os.path.join(OUT, "_dl"))))
    except Exception as e:  # noqa
        if not parts:
            raise
        break
t = pa.concat_tables(parts)
print("COLUMNS", t.column_names, "ROWS", t.num_rows, "SHARDS", len(parts))
meta = []
for i, row in enumerate(t.to_pylist()):
    a = row["audio"]
    data, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")  # source is float WAV; int16 read would give silence
    name = f"f{i:04d}.wav"
    sf.write(os.path.join(OUT, name), data, sr, subtype="PCM_16")
    meta.append({"file": name, "id": row.get("id"), "dur_s": round(len(data) / sr, 2), "sr": sr,
                 "ref": row.get("raw_transcription") or row.get("transcription"), "ref_norm": row.get("transcription")})
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), ensure_ascii=False, indent=0)
d = [m["dur_s"] for m in meta]
print(f"DONE {len(meta)} clips, total {sum(d)/60:.1f} min, min {min(d)} s, median {sorted(d)[len(d)//2]} s, max {max(d)} s, sr {set(m['sr'] for m in meta)}")
print("SAMPLE", meta[0]["ref"], "|", meta[0]["ref_norm"])
