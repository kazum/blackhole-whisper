"""Float32 PyTorch reference (as /work/ref_cer.py: greedy, full vocabulary, forced language, no timestamps, HF default
suppression, max_new_tokens 440, input truncated to 30 s by the processor), but also storing the generated token ids
(after the forced prompt, end of text included) so they can be compared with the Blackhole ids. Resumable: clips already
in the output file are skipped. 8 threads.

usage (container): nice -n 19 python3 ref_ids.py <ja|en> <clip dir> <out.jsonl> [--limit N] [--batch B]
"""
import argparse, json, os, time
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ap = argparse.ArgumentParser()
ap.add_argument("lang"); ap.add_argument("clip_dir"); ap.add_argument("out")
ap.add_argument("--limit", type=int); ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--timestamps", action="store_true", help="diagnostic: return_timestamps=True (decoding mode of faster-whisper / the V100 server), still greedy")
ap.add_argument("--only", help="comma-separated file names: only these (in this order)")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("REF_THREADS", "6")))
repo = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(repo)
model = WhisperForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float32).eval()
meta = json.load(open(os.path.join(a.clip_dir, "meta.json")))
if a.limit:
    meta = meta[:a.limit]
if a.only:
    by = {m["file"]: m for m in meta}
    meta = [by[f] for f in a.only.split(",")]
done = set()
if os.path.exists(a.out):
    done = {json.loads(l)["file"] for l in open(a.out) if l.strip()}
todo = [m for m in meta if m["file"] not in done]
print(f"INFO ref {a.lang} {a.clip_dir}: {len(meta)} clips, {len(done)} done, {len(todo)} to do", flush=True)
B, t_all = a.batch, time.perf_counter()
with open(a.out, "a") as f, torch.inference_mode():
    for i in range(0, len(todo), B):
        chunk = todo[i:i + B]
        audios = []
        for m in chunk:
            x = sf.read(os.path.join(a.clip_dir, m["file"]), dtype="float32", always_2d=True)[0].mean(axis=1)
            audios.append(x)
        feats = proc(audios, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        t = time.perf_counter()
        out = model.generate(feats.input_features, attention_mask=feats.attention_mask, language=a.lang, task="transcribe",
                             return_timestamps=a.timestamps, num_beams=1, do_sample=False, max_new_tokens=440)
        w = (time.perf_counter() - t) / len(chunk)
        for m, seq in zip(chunk, out.tolist()):
            # drop the forced prompt (<|startoftranscript|> <|lang|> <|transcribe|> <|notimestamps|>) and the padding after eos
            # transformers returns the generated tokens without the forced prompt (kept if a version includes it);
            # cut at the first end of text and store it (a sequence that ran into the token limit has none)
            ids = seq[4:] if len(seq) >= 4 and seq[0] == 50258 else seq
            if 50257 in ids:
                ids = ids[:ids.index(50257)]
            ids = ids + [50257] if len(ids) < 440 else ids
            text = proc.decode(ids, skip_special_tokens=True)
            f.write(json.dumps({"file": m["file"], "dur_s": m["dur_s"], "hyp": text, "ids": ids, "tokens": len(ids),
                                "wall_ms": round(w * 1e3, 1)}, ensure_ascii=False) + "\n")
        f.flush()
        if (i // B) % 25 == 0:
            print(f"PROGRESS ref {len(done) + i + len(chunk)}/{len(meta)} {time.perf_counter()-t_all:.0f}s", flush=True)
print(f"DONE ref {a.lang} {a.clip_dir}: {len(todo)} clips in {time.perf_counter()-t_all:.1f} s", flush=True)
