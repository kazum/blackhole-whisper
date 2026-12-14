"""How far an encoder variant moves the DECODER's predictions from the float model's: a measure with far more
resolution than the error rate of the transcripts (which moves by a few edits per thousand clips between variants).

  python3 /work/enc_nll.py prep [--n 150] [--langs ja,en]          host only (no device): float model, once
  cd /tt && python3 /work/enc_nll.py run [--n 150] [--langs ja,en] [--base fast9] variant ...

prep: per clip the float model's greedy transcript and, teacher-forced on (A) that transcript and (B) the reference
text, the float model's next-token distribution at every position (its 64 most likely tokens and the rest as one
lump) -> /work/cache/nll_<lang>.pt.
run: the variant's encoder output (device, traced, the variant's front end) goes through the SAME float32 decoder
(host), teacher-forced on the same tokens. Per variant, per token (the task prefix is not counted):
  KL     KL(float || variant) of the next-token distribution on the float model's greedy path (lumped as above):
         what the encoder's numerics do to the decoder's view, 0 = the float model
  flips  positions where the variant's most likely token is not the float model's (per 1000 tokens), on that path
  dNLL   the variant's negative log-likelihood of the reference text minus the float model's (> 0: the reference
         became less likely)
and the paired difference to --base with a bootstrap 95% interval over clips (2000 resamples).
"""
import argparse, copy, json, os, sys, time
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["prep", "run"])
ap.add_argument("variants", nargs="*")
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--langs", default="ja,en")
ap.add_argument("--base", default="")
ap.add_argument("--suffix", default="", help="clip set: '' (test), _dev, _train")
a = ap.parse_intermixed_args()
LANGS = a.langs.split(",")
REPO = "openai/whisper-large-v3-turbo"
TOPK = 64
NAME = {"ja": "japanese", "en": "english"}
torch.set_num_threads(16)
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
cfg = hf.config
cache = lambda lang: f"/work/cache/nll{a.suffix}_{lang}.pt"
clips = lambda lang: f"/work/fleurs_{lang}{a.suffix}"


def feats_of(lang, m):
    audio, _ = sf.read(os.path.join(clips(lang), m["file"]), dtype="float32")
    return proc(audio, sampling_rate=16000, return_tensors="pt").input_features


def logp_of(dec, proj, enc_out, ids):
    """teacher-forced log-probabilities [T - 1, vocab] of ids[1:] given ids[:-1]"""
    h = dec(input_ids=ids[None, :-1], encoder_hidden_states=enc_out[None]).last_hidden_state
    return torch.log_softmax(proj(h)[0].double(), -1)


def lump(lp):
    """[T, V] log-probabilities -> (indices [T, K], log p [T, K], log of the remaining mass [T])"""
    v, i = lp.topk(TOPK, -1)
    rest = torch.log1p(-v.exp().sum(-1).clamp(max=1 - 1e-12))
    return i, v, rest


if a.mode == "prep":
    with torch.no_grad():
        for lang in LANGS:
            meta = json.load(open(os.path.join(clips(lang), "meta.json")))[:a.n]
            proc.tokenizer.set_prefix_tokens(language=NAME[lang], task="transcribe", predict_timestamps=False)
            prefix = torch.tensor(proc.tokenizer("").input_ids[:-1])                  # sot, language, task, no timestamps
            rows, t0 = [], time.time()
            for j, m in enumerate(meta):
                f = feats_of(lang, m)
                eo = hf.model.encoder(f).last_hidden_state[0]
                g = hf.generate(f, language=NAME[lang], task="transcribe", num_beams=1, do_sample=False, max_new_tokens=200)[0]
                g = g[(g == prefix[0]).nonzero()[0, 0]:] if (g == prefix[0]).any() else torch.cat([prefix, g])
                if g[-1] != cfg.eos_token_id:
                    g = torch.cat([g, torch.tensor([cfg.eos_token_id])])
                r = torch.tensor(proc.tokenizer(m["ref"]).input_ids)
                row = {"file": m["file"]}
                for key, ids in (("g", g), ("r", r)):
                    assert (ids[:len(prefix)] == prefix).all(), (key, ids[:6], prefix)
                    lp = logp_of(hf.model.decoder, hf.proj_out, eo, ids)[len(prefix) - 1:]     # the text tokens and the end
                    tgt = ids[len(prefix):]
                    i, v, rest = lump(lp)
                    row[key] = dict(ids=ids, idx=i.to(torch.int32), lp=v.float(), rest=rest.float(), lp_tok=lp.gather(1, tgt[:, None])[:, 0].float())
                rows.append(row)
                if j % 25 == 0:
                    print(f"PREP {lang} {j}/{len(meta)} {time.time() - t0:.0f} s: greedy {len(g)} tokens, NLL/token greedy path "
                          f"{-float(row['g']['lp_tok'].mean()):.3f}, reference {-float(row['r']['lp_tok'].mean()):.3f}", flush=True)
            torch.save({"prefix": prefix, "rows": rows}, cache(lang))
            print(f"PREP {lang}: {len(rows)} clips -> {cache(lang)}", flush=True)
    sys.exit(0)

import ttnn
sys.path.insert(0, "/work")
import enc_variants as E
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F
from models.demos.audio.whisper.demo import demo as D

dec, proj = copy.deepcopy(hf.model.decoder).float().eval(), copy.deepcopy(hf.proj_out).float().eval()
data = {lang: torch.load(cache(lang)) for lang in LANGS}
for lang in LANGS:
    data[lang]["rows"] = data[lang]["rows"][:a.n]
    data[lang]["feats"] = [feats_of(lang, r) for r in data[lang]["rows"]]
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
res = {}                                                   # variant -> lang -> [clips, 4]: tokens, KL, flips, dNLL (sums)
rng = np.random.default_rng(0)


def boot(x, w):
    """per-token mean of the per-clip sums x (weights: tokens w): value and 95% interval over clips"""
    idx = rng.integers(0, len(x), (2000, len(x)))
    b = x[idx].sum(1) / w[idx].sum(1)
    return x.sum() / w.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def report(name):
    for lang in LANGS + (["all"] if len(LANGS) > 1 else []):
        get = lambda n: np.concatenate([res[n][l] for l in LANGS]) if lang == "all" else res[n][lang]
        r = get(name)
        msg = (f"NLL {name:44s} {lang:3s} {len(r):4d} clips {int(r[:, 0].sum()):6d} tokens: KL {r[:, 1].sum() / r[:, 0].sum() * 1e3:7.3f} e-3  "
               f"flips {r[:, 2].sum() / r[:, 0].sum() * 1e3:6.2f} /1000  dNLL(ref) {r[:, 3].sum() / r[:, 4].sum() * 1e3:+7.3f} e-3")
        if a.base and a.base in res and a.base != name:
            b = get(a.base)
            for col, w, lab in ((1, 0, "KL"), (2, 0, "flips"), (3, 4, "dNLL")):
                v, lo, hi = boot(r[:, col] - b[:, col], r[:, w])
                msg += f" | {lab} - base {v * 1e3:+.3f} ({lo * 1e3:+.3f} .. {hi * 1e3:+.3f})"
        print(msg, flush=True)


try:
    mapper = ttnn.ReplicateTensorToMesh(dev)
    params, head, kv, cross = D.init_conditional_generation_tt_model(hf.to(torch.bfloat16), cfg, dev, mapper, max_seq_len=32)
    ttnn.deallocate(head)
    names = ([a.base] if a.base and a.base not in a.variants else []) + a.variants
    for name in names:
        knobs, fr = E.resolve(name)
        E.set_front_end(**fr)
        encoder = E.make_encoder(knobs)
        front = lambda f: F.preprocess_encoder_inputs(cfg, f.unsqueeze(1), parameters=params.encoder, device=dev,
                                                      weights_mesh_mapper=mapper, input_mesh_mapper=mapper)
        emb = front(data[LANGS[0]]["feats"][0])
        tin = ttnn.allocate_tensor_on_device(ttnn.Shape(list(emb.shape)), emb.dtype, emb.layout, dev, ttnn.DRAM_MEMORY_CONFIG)
        E.put_embedding(emb, tin)
        ttnn.deallocate(emb)
        w = encoder(cfg, tin, parameters=params.encoder)
        ttnn.synchronize_device(dev)
        ttnn.deallocate(w, force=True)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        tout = encoder(cfg, tin, parameters=params.encoder)
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        res[name] = {}
        with torch.no_grad():
            for lang in LANGS:
                npre = len(data[lang]["prefix"])
                rows = []
                for row, f in zip(data[lang]["rows"], data[lang]["feats"]):
                    e = front(f)
                    E.put_embedding(e, tin)
                    ttnn.deallocate(e)
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                    eo = ttnn.to_torch(tout).float().reshape(-1, cfg.d_model)[:1500]
                    g, r = row["g"], row["r"]
                    lp = logp_of(dec, proj, eo, g["ids"])[npre - 1:]
                    idx = g["idx"].long()
                    q = lp.gather(1, idx)
                    qrest = torch.log1p(-q.exp().sum(-1).clamp(max=1 - 1e-12))
                    p, prest = g["lp"].double(), g["rest"].double()
                    kl = (p.exp() * (p - q)).sum(-1) + prest.exp() * (prest - qrest)
                    flips = (lp.argmax(-1) != idx[:, 0]).sum()
                    lr = logp_of(dec, proj, eo, r["ids"])[npre - 1:]
                    dnll = (r["lp_tok"].double() - lr.gather(1, r["ids"][npre:, None])[:, 0]).sum()
                    rows.append([len(kl), float(kl.sum()), float(flips), float(dnll), len(lr)])
                res[name][lang] = np.array(rows)
        ttnn.release_trace(dev, tid)
        ttnn.deallocate(tin)
        report(name)
    torch.save(res, f"/work/cache/nll_res_{int(time.time())}.pt")
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "Out of Memory" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+4])[:800]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-6:], flush=True)
ttnn.close_mesh_device(dev)
