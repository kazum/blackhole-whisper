"""Reference transcription of the clip set with the original PyTorch model on the host CPU (float32, greedy).

Same decoding settings as tt_whisper_cer.py (language=ja, no timestamps, no fallback), so the difference to the
Blackhole results isolates the numerical approximations of the tt-metal implementation.
usage (inside the container): python3 /work/ref_cer.py /work/fleurs_ja /work/cer/ref_fp32.jsonl
"""
import json, os, sys, time
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

clip_dir, out_path = sys.argv[1], sys.argv[2]
torch.set_num_threads(16)
repo = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(repo)
model = WhisperForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float32).eval()
meta = json.load(open(os.path.join(clip_dir, "meta.json")))
B = 4
t_all = time.perf_counter()
with open(out_path, "w") as f, torch.inference_mode():
    for i in range(0, len(meta), B):
        chunk = meta[i:i + B]
        audios = [sf.read(os.path.join(clip_dir, m["file"]), dtype="float32")[0] for m in chunk]
        feats = proc(audios, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        t = time.perf_counter()
        ids = model.generate(feats.input_features, attention_mask=feats.attention_mask, language="ja", task="transcribe",
                             return_timestamps=False, num_beams=1, do_sample=False, max_new_tokens=440)
        w = (time.perf_counter() - t) / len(chunk)
        for m, text in zip(chunk, proc.batch_decode(ids, skip_special_tokens=True)):
            f.write(json.dumps({"file": m["file"], "dur_s": m["dur_s"], "hyp": text, "wall_ms": round(w * 1e3, 1)}, ensure_ascii=False) + "\n")
        f.flush()
        if i % 100 == 0:
            print(f"PROGRESS ref {i}/{len(meta)} {time.perf_counter()-t_all:.0f}s", flush=True)
print(f"DONE ref: {len(meta)} clips in {time.perf_counter()-t_all:.1f} s", flush=True)
