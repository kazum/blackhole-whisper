"""ENC_EARLY: the encoder's output and the 8 resident K/V views, switch off against on, per clip.
  cd /tt && ENC_EARLY=0|1 timeout 1500 python3 /work/enc_eq_check.py <label> <out.pt> [n per language]
  python3 /work/enc_eq_check.py cmp <a.pt> <b.pt>
One process per mode (as fe_check.py). The first n clips of fleurs_ja and of fleurs_en (meta order), each encoded
twice in a row through the pipeline's encode() (FE_SHORT=1 path, the trace); after each: the encoder's output (copied
out inside the trace, EncPipe.etap; rows 0..1499 as raw bfloat16 bytes, sha1) and per-frame checksums of the 8 views
(as fe_check.py)."""
import hashlib, json, os, sys
import torch

if sys.argv[1] == "cmp":
    A, B = torch.load(sys.argv[2]), torch.load(sys.argv[3])
    bad = 0
    for a, b in zip(A["clips"], B["clips"]):
        assert a["p"] == b["p"]
        same_out = a["out"] == b["out"]
        same_kv = all(torch.equal(x, y) for r in (0, 1) for x, y in zip(a[f"v{r}"], b[f"v{r}"]))
        rep = a["out"][0] == a["out"][1] and b["out"][0] == b["out"][1]
        bad += not (same_out and same_kv)
        if not (same_out and same_kv and rep):
            print(f"DIFF {a['p']}: output {same_out} K/V {same_kv} self-repeat {rep}", flush=True)
    print(f"SUMMARY {A['label']} vs {B['label']}: {len(A['clips'])} clips (x2 encodes), {len(A['clips']) - bad} with byte-identical "
          f"encoder output and K/V views", flush=True)
    sys.exit(0)

import soundfile as sf
import ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sram_whisper as SW
import enc_variants
from enc_pipe import EncPipe
from feat_fast import FastLogMel

label, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 30
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
try:
    enc_variants.install("fast12")
    w = SW.SramWhisper(dev, "ja", json.load(open("/work/vocab/keep_ja_100.json")), {}, lookahead=2)
    pipe = w.enc_pipe = EncPipe(w)
    pipe.etap = "auto"
    w.feat_fast = FastLogMel(w.proc.feature_extractor)
    pick = []
    for lang in ("ja", "en"):
        meta = json.load(open(f"/work/fleurs_{lang}/meta.json"))
        pick += [f"/work/fleurs_{lang}/{m['file']}" for m in meta[:n]]

    def fhash(v, j):
        x = v.view(torch.int16).to(torch.int64)
        x = x.reshape(-1, x.shape[-1]) if j % 2 == 0 else x.reshape(-1, x.shape[-2], x.shape[-1]).permute(1, 0, 2).reshape(x.shape[-2], -1).T
        wts = torch.arange(1, x.shape[0] + 1, dtype=torch.int64).reshape(-1, 1) * 1000003
        return (x * wts).sum(0)
    views = lambda: [fhash(ttnn.to_torch(t), j) for j, t in enumerate(t for l in w.dec.layers for t in (l.kt, l.vt))]
    out = dict(label=label, early=os.environ.get("ENC_EARLY", "0"), clips=[])
    for i, p in enumerate(pick):
        a = sf.read(p, dtype="float32")[0]
        rec = dict(p=p, out=[])
        for rep in range(2):
            w.encode(a); ttnn.synchronize_device(dev)
            e = ttnn.to_torch(pipe.etap).reshape(-1, 1280)[:1500].contiguous().view(torch.int16)
            rec["out"].append(hashlib.sha1(e.numpy().tobytes()).hexdigest())
            rec[f"v{rep}"] = views()
        out["clips"].append(rec)
        print(f"CLIP {i} {p.split('/')[-2][-2:]}:{p.split('/')[-1]} out {rec['out'][0][:12]} repeat-same {rec['out'][0] == rec['out'][1]}", flush=True)
    torch.save(out, dst)
    print(f"SAVED {dst}", flush=True)
except Exception:
    import traceback
    traceback.print_exc()
ttnn.close_mesh_device(dev)
