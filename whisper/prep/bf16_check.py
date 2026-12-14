# all clips of both sets: ttnn's float32->bfloat16 (tile) conversion == torch .to(bfloat16)
import json, os, sys, torch, ttnn, soundfile as sf
sys.path.insert(0, "/work")
from transformers import WhisperProcessor
from feat_fast import FastLogMel
fe = FastLogMel(WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo").feature_extractor)
for lang in ("ja", "en"):
    d = f"/work/fleurs_{lang}"; bad = 0; meta = json.load(open(d + "/meta.json"))
    for m in meta:
        x = fe(sf.read(os.path.join(d, m["file"]), dtype="float32")[0]).unsqueeze(1)
        a = ttnn.to_torch(ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT))
        b = ttnn.to_torch(ttnn.from_torch(x.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT))
        c = ttnn.to_torch(ttnn.from_torch(x.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT))
        bad += not (torch.equal(a, b) and torch.equal(a, c))
    print("BF16", lang, len(meta), "clips, differing", bad, flush=True)
