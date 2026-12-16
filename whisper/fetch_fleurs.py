"""Download a public FLEURS split and unpack it (wav files + meta.json).

usage (inside the container): python3 /work/fetch_fleurs.py [ja_jp|en_us] [out_dir] [test|validation|train] [--expect N]
                              [--revision R]

The split's shard list is read from the dataset repository first (`google/fleurs`, branch `refs/convert/parquet`, or
--revision); all shards are then downloaded from that one commit, and any error stops the script. The number of clips
must equal the expected count: by default the number of lines of the reference id file of the same set in
cer_debug/ (g28_<lang>.jsonl, g28_dev_<lang>.jsonl, g28_train_<lang>.jsonl; 647 English and 650 Japanese test clips),
or --expect N (--expect 0: no check). meta.json is written last, only when everything succeeded, so a directory
without meta.json is incomplete; an out_dir that already holds a meta.json is refused (use a new directory).
Access is anonymous (no token is sent). Exit status 0 = complete set, 1 = download or count error, 2 = usage.
Prints REVISION <commit> (the dataset commit the files came from) and DONE <n> clips.
"""
import io, json, os, sys

args = [x for x in sys.argv[1:]]
opt = {"--expect": None, "--revision": "refs/convert/parquet"}
pos = []
while args:
    x = args.pop(0)
    if x in opt:
        if not args:
            sys.exit(f"fetch_fleurs.py: {x} needs a value")
        opt[x] = args.pop(0)
    elif x.startswith("-"):
        print(__doc__)
        sys.exit(2)
    else:
        pos.append(x)
LANG = pos[0] if len(pos) > 0 else "ja_jp"
OUT = pos[1] if len(pos) > 1 else "/work/fleurs_ja"
SPLIT = pos[2] if len(pos) > 2 else "test"
REPO = "google/fleurs"

HERE = os.path.dirname(os.path.abspath(__file__))
if opt["--expect"] is not None:
    EXPECT = int(opt["--expect"])
else:
    suf = {"test": "", "validation": "_dev", "train": "_train"}.get(SPLIT)
    ref = os.path.join(HERE, "cer_debug", f"g28{suf}_{LANG.split('_')[0]}.jsonl") if suf is not None else None
    if ref is None or not os.path.exists(ref):
        sys.exit(f"fetch_fleurs.py: no reference id file for {LANG} {SPLIT}: give the expected clip count with --expect N "
                 f"(--expect 0 skips the check)")
    EXPECT = sum(1 for l in open(ref) if l.strip())
if os.path.exists(os.path.join(OUT, "meta.json")):
    sys.exit(f"fetch_fleurs.py: {OUT} already holds a meta.json: give a new directory")
os.makedirs(OUT, exist_ok=True)

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
rev = api.dataset_info(REPO, revision=opt["--revision"], token=False).sha      # pin every shard to one commit
names = sorted(f.path for f in api.list_repo_tree(REPO, path_in_repo=f"{LANG}/{SPLIT}", revision=rev, repo_type="dataset",
                                                     token=False) if f.path.endswith(".parquet"))
want = [f"{LANG}/{SPLIT}/{k:04d}.parquet" for k in range(len(names))]
if not names or names != want:
    sys.exit(f"fetch_fleurs.py: unexpected shard list for {LANG}/{SPLIT} at {rev}: {names[:5]}{' ...' if len(names) > 5 else ''}")
print("REVISION", rev, "SHARDS", len(names), flush=True)
parts = [pq.read_table(hf_hub_download(REPO, n, repo_type="dataset", revision=rev, token=False,
                                       local_dir=os.path.join(OUT, "_dl"))) for n in names]   # any error ends the script
t = pa.concat_tables(parts)
print("COLUMNS", t.column_names, "ROWS", t.num_rows, "SHARDS", len(parts), flush=True)
if EXPECT and t.num_rows != EXPECT:
    sys.exit(f"fetch_fleurs.py: {t.num_rows} clips in {LANG}/{SPLIT}, expected {EXPECT}: incomplete or changed data set "
             f"(no meta.json written)")
meta = []
for i, row in enumerate(t.to_pylist()):
    a = row["audio"]
    data, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")  # source is float WAV; int16 read would give silence
    name = f"f{i:04d}.wav"
    sf.write(os.path.join(OUT, name), data, sr, subtype="PCM_16")
    meta.append({"file": name, "id": row.get("id"), "dur_s": round(len(data) / sr, 2), "sr": sr,
                 "ref": row.get("raw_transcription") or row.get("transcription"), "ref_norm": row.get("transcription")})
tmp = os.path.join(OUT, "meta.json.part")
with open(tmp, "w") as f:
    json.dump(meta, f, ensure_ascii=False, indent=0)
os.replace(tmp, os.path.join(OUT, "meta.json"))
d = [m["dur_s"] for m in meta]
print(f"DONE {len(meta)} clips, total {sum(d)/60:.1f} min, min {min(d)} s, median {sorted(d)[len(d)//2]} s, max {max(d)} s, sr {set(m['sr'] for m in meta)}")
print("SAMPLE", meta[0]["ref"], "|", meta[0]["ref_norm"])
