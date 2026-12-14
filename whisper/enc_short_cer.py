"""Host only (PyTorch float32, greedy): what does running the encoder on fewer than 1500 frames do to the TRANSCRIPTS?

The encoder is run on the first N frames (positions 0 .. N - 1) of the usual 30-s padded input, the decoder cross-attends
over those N frames only. Policies (N per clip from its duration d, in seconds; 50 frames per second):
  full       N = 1500 (the model as it is)
  m<sec>     N = ceil((d + sec) * 50), e.g. m0.5, m2, m5
  b<frames>  N = <frames> when (d + 1) * 50 <= <frames>, else 1500 (one extra encoder shape), e.g. b750, b1000
Decoding: own greedy loop (forced prompt of the language, HF suppress / begin-suppress lists, no timestamps, at most
224 new tokens, no fallback) so that every policy is decoded by the same code; `check=<n>` compares the loop with
model.generate on the first n clips at full length.
usage (inside the container, through tools/cjob.sh):
  python3 /work/enc_short_cer.py <ja|en> <clip dir> <out prefix> <policy,policy,...> [limit=N] [threads=8] [check=0]
writes <out prefix>_<policy>.jsonl with {"file", "hyp", "ids", "n_frames", "wall_ms"} (eval_sets.py reads them)."""
import json, math, os, sys, time
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

lang, clip_dir, prefix, pols = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
opt = dict(a.split("=", 1) for a in sys.argv[5:])
torch.set_num_threads(int(opt.get("threads", 8)))
REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
model = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
enc, dec = model.model.encoder, model.model.decoder
gc = model.generation_config
prompt = [gc.decoder_start_token_id] + [t for _, t in proc.get_decoder_prompt_ids(language=lang, task="transcribe", no_timestamps=True)]
EOT = gc.eos_token_id
sup = torch.tensor(sorted(set(gc.suppress_tokens or [])), dtype=torch.long)
bsup = torch.tensor(sorted(set(gc.begin_suppress_tokens or [])), dtype=torch.long)
TS0 = proc.tokenizer.convert_tokens_to_ids("<|notimestamps|>") + 1      # first timestamp token: never emitted here
MAXNEW = 224
meta = json.load(open(os.path.join(clip_dir, "meta.json")))
if "limit" in opt:
    meta = meta[:int(opt["limit"])]


def frames(pol, d):
    if pol == "full":
        return 1500
    if pol[0] == "m":
        return min(1500, math.ceil((d + float(pol[1:])) * 50))
    if pol[0] == "b":
        n = int(pol[1:])
        return n if (d + 1) * 50 <= n else 1500
    raise ValueError(pol)


def encode(fe, n):                      # fe: conv front end output [1, 1500, 1280] before the position embedding
    x = fe[:, :n] + enc.embed_positions.weight[:n]
    for layer in enc.layers:
        o = layer(x, None)
        x = o[0] if isinstance(o, tuple) else o      # (transformers 5 returns the tensor)
    return enc.layer_norm(x)


def greedy(h):
    ids = list(prompt)
    out = dec(input_ids=torch.tensor([ids]), encoder_hidden_states=h, use_cache=True)
    past = out.past_key_values
    new = []
    for i in range(MAXNEW):
        logits = model.proj_out(out.last_hidden_state[:, -1])[0]
        logits[sup] = -math.inf
        logits[TS0:] = -math.inf
        if i == 0:
            logits[bsup] = -math.inf
        t = int(logits.argmax())
        new.append(t)
        if t == EOT:
            break
        out = dec(input_ids=torch.tensor([[t]]), encoder_hidden_states=h, past_key_values=past, use_cache=True)
        past = out.past_key_values
    return new


outs = {p: open(f"{prefix}_{p}.jsonl", "w") for p in pols}
ncheck, nsame = int(opt.get("check", 0)), 0
t_all = time.perf_counter()
with torch.inference_mode():
    for i, m in enumerate(meta):
        audio, sr = sf.read(os.path.join(clip_dir, m["file"]), dtype="float32")
        assert sr == 16000
        f = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
        fe = torch.nn.functional.gelu(enc.conv2(torch.nn.functional.gelu(enc.conv1(f)))).permute(0, 2, 1)
        done = {}
        for p in pols:
            n = frames(p, m["dur_s"])
            if n not in done:
                t = time.perf_counter()
                ids = greedy(encode(fe, n))
                done[n] = (ids, (time.perf_counter() - t) * 1e3)
            ids, w = done[n]
            outs[p].write(json.dumps({"file": m["file"], "dur_s": m["dur_s"], "hyp": proc.tokenizer.decode(ids, skip_special_tokens=True),
                                      "ids": ids, "n_frames": n, "tokens": len(ids), "wall_ms": round(w, 1)}, ensure_ascii=False) + "\n")
            outs[p].flush()
        if i < ncheck:
            g = model.generate(f, language=lang, task="transcribe", return_timestamps=False, num_beams=1, do_sample=False, max_new_tokens=MAXNEW)
            a = proc.batch_decode(g, skip_special_tokens=True)[0]
            b = proc.tokenizer.decode(greedy(encode(fe, 1500)), skip_special_tokens=True)
            nsame += a == b
            print(f"CHECK {m['file']} loop == generate: {a == b}" + ("" if a == b else f"\n  generate: {a}\n  loop:     {b}"), flush=True)
        if i % 50 == 0:
            print(f"PROGRESS {lang} {i}/{len(meta)} {time.perf_counter() - t_all:.0f}s", flush=True)
if ncheck:
    print(f"CHECK loop == generate on {nsame}/{min(ncheck, len(meta))} clips", flush=True)
print(f"DONE {lang}: {len(meta)} clips, policies {pols}, {time.perf_counter() - t_all:.0f} s", flush=True)
