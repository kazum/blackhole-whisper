"""Float32 PyTorch, greedy WITH timestamps (return_timestamps=True, single 30-s window, beam 1, no sampling); keeps the
raw generated ids (timestamp tokens included) and the text with timestamp tokens removed. Resumable. 4 threads.
--diag (optional, needs <notimestamp ref.jsonl>): from the same encoder output also
  nospeech  = P(<|nospeech|>) at the first decoder position (input [<|startoftranscript|>] only, as openai-whisper's
              no_speech_prob at the sot index),
  avg_lp    = mean log-probability of the stored no-timestamp output (its ids incl. end of text, teacher-forced
              behind [sot, lang, transcribe, notimestamps]).
usage (container): nice -n 19 python3 ts_ids.py <ja|en> <clip dir> <out.jsonl> [--limit N] [--diag <ref.jsonl>]
"""
import argparse, json, os, time
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput

ap = argparse.ArgumentParser()
ap.add_argument("lang"); ap.add_argument("clip_dir"); ap.add_argument("out")
ap.add_argument("--limit", type=int); ap.add_argument("--batch", type=int, default=4); ap.add_argument("--diag")
a = ap.parse_args()
torch.set_num_threads(4)
repo = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(repo)
tok = proc.tokenizer
model = WhisperForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float32).eval()
SOT, EOT, NOSP, NOTS, TS0 = 50258, 50257, 50363, 50364, 50365
LANG, TRANS = tok.convert_tokens_to_ids(f"<|{a.lang}|>"), tok.convert_tokens_to_ids("<|transcribe|>")
meta = json.load(open(os.path.join(a.clip_dir, "meta.json")))
if a.limit:
    meta = meta[:a.limit]
nots = {}
if a.diag:
    nots = {r["file"]: r for r in map(json.loads, open(a.diag))}
    meta = [m for m in meta if m["file"] in nots]
done = set()
if os.path.exists(a.out):
    done = {json.loads(l)["file"] for l in open(a.out) if l.strip()}
todo = [m for m in meta if m["file"] not in done]
print(f"INFO ts {a.lang} {a.clip_dir}: {len(meta)} clips, {len(done)} done, {len(todo)} to do", flush=True)
B, t_all = a.batch, time.perf_counter()
with open(a.out, "a") as f, torch.inference_mode():
    for i in range(0, len(todo), B):
        chunk = todo[i:i + B]
        audios = [sf.read(os.path.join(a.clip_dir, m["file"]), dtype="float32", always_2d=True)[0].mean(axis=1) for m in chunk]
        feats = proc(audios, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        t = time.perf_counter()
        enc = model.model.encoder(feats.input_features).last_hidden_state
        out = model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=enc), attention_mask=feats.attention_mask,
                             language=a.lang, task="transcribe", return_timestamps=True, num_beams=1, do_sample=False,
                             max_new_tokens=440)
        diag = [{} for _ in chunk]
        if a.diag:
            # no-speech probability: logits at the sot position
            lg = model(encoder_outputs=(enc,), decoder_input_ids=torch.full((len(chunk), 1), SOT)).logits[:, 0]
            ps = torch.softmax(lg.float(), -1)[:, NOSP]
            for j, m in enumerate(chunk):
                ids = nots[m["file"]]["ids"]
                inp = torch.tensor([[SOT, LANG, TRANS, NOTS] + ids[:-1]])
                lp = torch.log_softmax(model(encoder_outputs=(enc[j:j + 1],), decoder_input_ids=inp).logits[0, 3:].float(), -1)
                s = lp[torch.arange(len(ids)), torch.tensor(ids)]
                diag[j] = dict(nospeech=float(ps[j]), avg_lp=round(float(s.mean()), 4), nots_hyp=nots[m["file"]]["hyp"])
        w = (time.perf_counter() - t) / len(chunk)
        for j, (m, seq) in enumerate(zip(chunk, out.tolist())):
            ids = seq[4:] if len(seq) >= 4 and seq[0] == SOT else seq
            if EOT in ids:
                ids = ids[:ids.index(EOT)]
            ids = ids + [EOT] if len(ids) < 440 else ids
            text = tok.decode([x for x in ids if x < EOT], skip_special_tokens=True)
            f.write(json.dumps({"file": m["file"], "dur_s": m["dur_s"], "hyp": text, "ids": ids, "tokens": len(ids),
                                "n_ts": sum(x >= TS0 for x in ids), **diag[j], "wall_ms": round(w * 1e3, 1)}, ensure_ascii=False) + "\n")
        f.flush()
        if (i // B) % 25 == 0:
            print(f"PROGRESS ts {len(done) + i + len(chunk)}/{len(meta)} {time.perf_counter()-t_all:.0f}s", flush=True)
print(f"DONE ts {a.lang} {a.clip_dir}: {len(todo)} clips in {time.perf_counter()-t_all:.1f} s", flush=True)
