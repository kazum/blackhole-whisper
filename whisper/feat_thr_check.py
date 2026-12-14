"""Host-only: are FastLogMel's features the same bits at other torch thread counts? feat_thr_check.py <clips per lang> <threads,...>"""
import sys, os, json
import soundfile as sf
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import WhisperProcessor
from feat_fast import FastLogMel
NC = int(sys.argv[1]); TH = [int(x) for x in sys.argv[2].split(",")]
ff = FastLogMel(WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo").feature_extractor)
clips = [sf.read(f"/work/fleurs_{l}/{r['file']}", dtype="float32")[0] for l in ("ja", "en") for r in json.load(open(f"/work/fleurs_{l}/meta.json"))[:NC]]
torch.set_num_threads(16)
ref = [ff(c) for c in clips]
for t in TH:
    torch.set_num_threads(t)
    bad = sum(not torch.equal(ff(c).view(torch.int32), r.view(torch.int32)) for c, r in zip(clips, ref))
    print(f"threads {t}: {len(clips) - bad}/{len(clips)} equal to 16 threads", flush=True)
