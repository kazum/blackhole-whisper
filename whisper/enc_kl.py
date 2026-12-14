"""Does an encoder variant change what the decoder sees? A continuous, paired measure (CER on 650 clips moves by
+-0.05 pt from rounding noise alone).

  cd /tt && python3 /work/enc_kl.py [--n 100] [--langs ja en] variant [variant ...]

Per clip (every (len/n)-th clip of /work/fleurs_<lang>):
  teacher   PyTorch float32: encoder output E_ref, greedy transcript T (hf.generate, beam 1), and the logits of one
            teacher-forced decoder pass over T with E_ref
  variant   the device encoder (tt-metal's conv front end + the enc_variants variant, one trace) gives E_v; the SAME
            float32 PyTorch decoder is run teacher-forced over T with E_v
  reported  KL(p_ref || p_v) per predicted token (nats; positions after the 4 prompt tokens, end of text included),
            the share of positions whose argmax differs from the teacher's, the change of the teacher tokens' log
            probability, and the encoder output error / frame PCC.
The decoder is PyTorch float32 for every variant, so only the encoder differs. Variants are compared pairwise on the
same clips (bootstrap over clips).
"""
import argparse, json, os, random, sys, time
import numpy as np
import soundfile as sf
import torch
import ttnn
from transformers import WhisperForConditionalGeneration, WhisperProcessor
sys.path.insert(0, "/work")
import enc_variants as E
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F
from models.demos.audio.whisper.demo import demo as D

ap = argparse.ArgumentParser()
ap.add_argument("variants", nargs="+")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--langs", nargs="+", default=["ja", "en"])
a = ap.parse_intermixed_args()

REPO = "openai/whisper-large-v3-turbo"
NPRE = 4
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
cfg = hf.config
tok = proc.tokenizer
EOT = tok.eos_token_id


def teacher_forced(ids, e):
    """log-probabilities [len(ids) - NPRE, vocab] of the tokens after the prompt, given encoder output e [1, 1500, d]"""
    h = hf.model.decoder(input_ids=ids[None, :-1], encoder_hidden_states=e).last_hidden_state[0, NPRE - 1:]
    return torch.log_softmax(hf.proj_out(h).float(), -1)


clips = []
t0 = time.time()
with torch.no_grad():
    for lang in a.langs:
        meta = json.load(open(f"/work/fleurs_{lang}/meta.json"))
        for m in meta[::max(1, len(meta) // a.n)][:a.n]:
            audio, _ = sf.read(f"/work/fleurs_{lang}/{m['file']}", dtype="float32")
            f = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
            ids = hf.generate(f, language=lang, task="transcribe", num_beams=1, do_sample=False, max_new_tokens=224)[0]
            pre = torch.tensor(tok.convert_tokens_to_ids(["<|startoftranscript|>", f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>"]))
            if int(ids[0]) != int(pre[0]):                       # this transformers version returns the text tokens only
                ids = torch.cat([pre, ids])
            if int(ids[-1]) != EOT:
                ids = torch.cat([ids, torch.tensor([EOT])])
            assert torch.equal(ids[:NPRE], pre), tok.decode(ids[:6])
            e = hf.model.encoder(f).last_hidden_state
            lp = teacher_forced(ids, e)
            clips.append(dict(lang=lang, file=m["file"], feats=f, ids=ids, e=e[0].clone(), lp=lp.half(), top=lp.argmax(-1)))
print(f"INFO {len(clips)} clips, teacher done in {time.time() - t0:.0f} s; predicted tokens {sum(len(c['top']) for c in clips)}; "
      f"teacher argmax = transcript token on {np.mean([float((c['top'] == c['ids'][NPRE:]).float().mean()) for c in clips]) * 100:.2f}% of them", flush=True)

import copy
hf_dev = copy.deepcopy(hf)            # init_conditional_generation_tt_model casts the model it is given to bfloat16
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
rel = lambda x, y: float((x - y).norm() / y.norm())
res = {}
try:
    mapper = ttnn.ReplicateTensorToMesh(dev)
    params, head, kv, cross = D.init_conditional_generation_tt_model(hf_dev.to(torch.bfloat16), cfg, dev, mapper, max_seq_len=32)
    ttnn.deallocate(head)
    del hf_dev

    def front(c):
        return F.preprocess_encoder_inputs(cfg, c["feats"].unsqueeze(1), parameters=params.encoder, device=dev,
                                           weights_mesh_mapper=mapper, input_mesh_mapper=mapper)

    for name in a.variants:
        knobs, fr = E.resolve(name)
        E.set_front_end(**fr)
        encoder = E.make_encoder(knobs)
        emb = front(clips[0])
        tin = ttnn.allocate_tensor_on_device(ttnn.Shape(list(emb.shape)), emb.dtype, emb.layout, dev, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.copy(emb, tin)
        w = encoder(cfg, tin, parameters=params.encoder); ttnn.synchronize_device(dev); ttnn.deallocate(w, force=True)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        tout = encoder(cfg, tin, parameters=params.encoder)
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        rows = []
        t0 = time.time()
        with torch.no_grad():
            for c in clips:
                e = front(c); ttnn.copy(e, tin); ttnn.deallocate(e)
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                ev = ttnn.to_torch(tout).float().reshape(-1, cfg.d_model)[:1500]
                lp = teacher_forced(c["ids"], ev[None])
                ref = c["lp"].float()
                kl = (ref.exp() * (ref - lp)).sum(-1)                      # per position
                tgt = c["ids"][NPRE:, None]
                dll = (lp.gather(1, tgt) - ref.gather(1, tgt))[:, 0]       # teacher tokens' log-probability change
                pcc = float(np.mean([np.corrcoef(ev[t].numpy(), c["e"][t].numpy())[0, 1] for t in range(0, 1500, 25)]))
                rows.append(dict(lang=c["lang"], n=len(kl), kl=float(kl.sum()), klmax=float(kl.max()),
                                 flips=int((lp.argmax(-1) != c["top"]).sum()), dll=float(dll.sum()),
                                 err=rel(ev, c["e"]), pcc=pcc))
        ttnn.release_trace(dev, tid)
        ttnn.deallocate(tin); ttnn.deallocate(emb)
        res[name] = rows
        for lang in a.langs + ["all"]:
            r = [x for x in rows if lang in (x["lang"], "all")]
            n = sum(x["n"] for x in r)
            print(f"RES {name:22s} {lang:3s} {len(r):4d} clips {n:6d} tokens: KL {sum(x['kl'] for x in r) / n * 1e3:7.3f} mnat/token "
                  f"(worst token {max(x['klmax'] for x in r):.3f} nat)  argmax != teacher {sum(x['flips'] for x in r):4d} ({sum(x['flips'] for x in r) / n * 100:.3f}%)  "
                  f"teacher log-prob {sum(x['dll'] for x in r) / n * 1e3:+7.3f} mnat/token  encoder err {np.mean([x['err'] for x in r]) * 100:5.2f}%  "
                  f"frame pcc {np.mean([x['pcc'] for x in r]):.5f}  ({time.time() - t0:.0f} s)", flush=True)
    # paired comparisons against the first variant
    base = a.variants[0]
    rng = random.Random(0)
    for name in a.variants[1:]:
        for lang in a.langs + ["all"]:
            idx = [i for i, x in enumerate(res[base]) if lang in (x["lang"], "all")]

            def stat(sel, key):
                n = sum(res[base][i]["n"] for i in sel)
                return (sum(res[name][i][key] for i in sel) - sum(res[base][i][key] for i in sel)) / n
            out = []
            for key, scale, unit in (("kl", 1e3, "mnat/token"), ("flips", 100, "% of tokens"), ("dll", 1e3, "mnat/token")):
                bs = sorted(stat([rng.choice(idx) for _ in idx], key) for _ in range(2000))
                out.append(f"{key} {stat(idx, key) * scale:+.3f} ({bs[50] * scale:+.3f} .. {bs[1949] * scale:+.3f}) {unit}")
            better = sum(res[name][i]["kl"] < res[base][i]["kl"] for i in idx)
            print(f"CMP {name} - {base} {lang:3s}: " + "; ".join(out) + f"; clips with lower KL {better}/{len(idx)}", flush=True)
    json.dump(res, open("/work/cer_debug/enc_kl_last.json", "w"))
except Exception as ex:  # noqa
    import traceback
    lines = [l.strip() for l in str(ex).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(ex))
    print(f"ERR {type(ex).__name__}: {msg[:1200]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(ex.__traceback__)][-5:], flush=True)
ttnn.close_mesh_device(dev)
