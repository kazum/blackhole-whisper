"""PyTorch fp32 reference for the decoder: per-layer inputs/outputs at every decode position of a real clip.

python3 layer_ref.py <wav> <language> <out.pt>
Greedy decode with HF Whisper large-v3-turbo, then one teacher-forced pass with hooks on every decoder layer
(causal masking makes it identical to token-by-token decoding).
"""
import sys, torch, soundfile as sf
from transformers import WhisperForConditionalGeneration, WhisperProcessor

wav, lang, out = sys.argv[1], sys.argv[2], sys.argv[3]
name = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(name)
model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float32).eval()
audio, sr = sf.read(wav, dtype="float32")
assert sr == 16000
feats = proc(audio, sampling_rate=sr, return_tensors="pt").input_features
with torch.no_grad():
    gen = model.generate(feats, language=lang, task="transcribe", num_beams=1, do_sample=False, max_new_tokens=200)
ids = gen[0].tolist()
start = model.config.decoder_start_token_id
if ids[0] != start:
    prompt = [start] + [t for _, t in proc.get_decoder_prompt_ids(language=lang, task="transcribe")]
    ids = prompt + ids
eos = model.config.eos_token_id
if ids[-1] == eos:
    ids = ids[:-1]
print("TEXT", proc.decode(ids, skip_special_tokens=True))
print("IDS", len(ids), ids[:8])
cap = {}
dec = model.model.decoder
hooks = []
for i, layer in enumerate(dec.layers):
    hooks.append(layer.register_forward_pre_hook(lambda m, a, k, i=i: cap.__setitem__(f"in{i}", (a[0] if a else k["hidden_states"]).detach()[0]), with_kwargs=True))
    hooks.append(layer.register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(f"out{i}", (o[0] if isinstance(o, tuple) else o).detach()[0])))
with torch.no_grad():
    enc = model.model.encoder(feats).last_hidden_state
    r = model(encoder_outputs=(enc,), decoder_input_ids=torch.tensor([ids]))
nxt = r.logits[0].argmax(-1).tolist()
print("NEXT-TOKEN agreement with greedy:", sum(a == b for a, b in zip(nxt[:-1], ids[1:])), "/", len(ids) - 1, "last ->", nxt[-1], "(eos)" if nxt[-1] == eos else "")
for h in hooks:
    h.remove()
torch.save({"ids": ids, "enc": enc[0], "logits": r.logits[0], **cap}, out)
print("SAVED", out, {k: tuple(v.shape) for k, v in cap.items()}, "enc", tuple(enc.shape))
