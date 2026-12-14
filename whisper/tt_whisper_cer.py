"""Transcribe a clip set on Blackhole with a chosen weight precision; one JSON line per clip (text + token ids).

usage (inside the container, PYTHONPATH=/tt):
  python3 tt_whisper_cer.py <config> <language> <clip_dir> <out.jsonl> [--keep keep.json] [--limit N]
config:
  stock       bfloat16 everywhere (tt-metal as shipped)
  dec8        decoder matrices (4 layers) and the vocabulary matrix in 8-bit block float
  dec8_head4  dec8, but the vocabulary matrix in 4-bit block float
  all8        dec8 plus the encoder matrices in 8-bit
--keep: JSON list of token ids that stay selectable; every other token is suppressed (emulates a pruned vocabulary).
Greedy decoding, batch 1, no VAD, no fallback.
"""
import argparse, json, os, time
import soundfile as sf
import torch
import ttnn
from transformers import AutoFeatureExtractor, AutoProcessor, WhisperForConditionalGeneration

from models.demos.audio.whisper.demo import demo as D
from models.demos.audio.whisper.tt.ttnn_optimized_functional_whisper import WHISPER_L1_SMALL_SIZE, WHISPER_TRACE_REGION_SIZE
from models.demos.audio.whisper.tt.whisper_generator import GenerationParams

ap = argparse.ArgumentParser()
ap.add_argument("cfg", choices=("stock", "dec8", "dec8_head4", "all8"))
ap.add_argument("language")
ap.add_argument("clip_dir")
ap.add_argument("out_path")
ap.add_argument("--keep")
ap.add_argument("--limit", type=int)
ap.add_argument("--fp32acc", action="store_true", help="32-bit accumulation in the decoder/FFN matmuls (tt-metal ships 16-bit)")
ap.add_argument("--ln32", action="store_true", help="32-bit accumulation (fp32_dest_acc_en) in the encoder layer norms only")
args = ap.parse_args()
cfg, repo = args.cfg, "openai/whisper-large-v3-turbo"
if args.fp32acc:
    import models.demos.audio.whisper.tt.ttnn_optimized_functional_whisper as _F
    _F.WHISPER_FFN_MATMUL_COMPUTE_KERNEL_CONFIG = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    print("PRECISION fp32 accumulation enabled for WHISPER_FFN_MATMUL_COMPUTE_KERNEL_CONFIG", flush=True)
LN32 = {"active": False, "calls": [], "dtypes": set()}
if args.ln32:   # only the encoder's layer norms (2 per layer + final) get fp32_dest_acc_en=True; decoder untouched
    import models.demos.audio.whisper.tt.ttnn_optimized_functional_whisper as _F
    _ln, _enc = ttnn.layer_norm, _F.encoder
    _LN32_CFG = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)

    def _layer_norm(*a, **k):
        if LN32["active"]:
            k["compute_kernel_config"] = _LN32_CFG
            LN32["calls"][-1] += 1
            out = _ln(*a, **k)
            LN32["dtypes"].add((str(a[0].dtype), str(out.dtype)))
            return out
        return _ln(*a, **k)

    def _encoder(*a, **k):
        LN32["active"] = True
        LN32["calls"].append(0)
        try:
            return _enc(*a, **k)
        finally:
            LN32["active"] = False
            print(f"LN32 encoder call {len(LN32['calls'])}: {LN32['calls'][-1]} layer_norm calls patched; "
                  f"(in, out) dtypes {sorted(LN32['dtypes'])}", flush=True)

    ttnn.layer_norm = _layer_norm
    _F.encoder = _encoder
keep = set(json.load(open(args.keep))) if args.keep else None


def load_ref(model_repo, language, task):
    m = WhisperForConditionalGeneration.from_pretrained(model_repo).to(torch.bfloat16).eval()
    if keep is not None:
        base = set(getattr(m.config, "suppress_tokens", None) or [])
        m.config.suppress_tokens = sorted(base | (set(range(m.config.vocab_size)) - keep))
        print(f"VOCAB keeping {len(keep)} of {m.config.vocab_size} tokens; {len(m.config.suppress_tokens)} suppressed", flush=True)
    return m, m.config, AutoProcessor.from_pretrained(model_repo, language=language, task=task), \
        AutoFeatureExtractor.from_pretrained(model_repo)


def cast(holder, dt, key="weight"):
    old = holder[key]
    holder[key] = ttnn.typecast(old, dt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(old)
    return 1


_init = D.init_conditional_generation_tt_model


def init(*a, **k):
    parameters, head, kv, cross = _init(*a, **k)
    n = 0
    if cfg != "stock":
        b8 = ttnn.bfloat8_b
        for lay in parameters.decoder.layers:
            for h in (lay.self_attn.query_key_value, lay.self_attn.out_proj, lay.encoder_attn.q_proj,
                      lay.encoder_attn.out_proj, lay.encoder_attn.key_value, lay.fc1, lay.fc2):
                n += cast(h, b8)
        new_head = ttnn.typecast(head, ttnn.bfloat4_b if cfg == "dec8_head4" else b8, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(head)
        head = new_head
        n += 1
        if cfg == "all8":
            for lay in parameters.encoder.layers:
                for h in (lay.self_attn.query_key_value, lay.self_attn.out_proj, lay.fc1, lay.fc2):
                    n += cast(h, b8)
    print(f"PRECISION config={cfg}: {n} weight tensors converted; head dtype {head.dtype}", flush=True)
    return parameters, head, kv, cross


HOLD = {}
_WG = D.WhisperGenerator


def WG(**kw):
    HOLD["g"] = _WG(**kw)
    return HOLD["g"]


D.load_conditional_generation_ref_model = load_ref
D.init_conditional_generation_tt_model = init
D.WhisperGenerator = WG

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=WHISPER_L1_SMALL_SIZE,
                            trace_region_size=WHISPER_TRACE_REGION_SIZE, num_command_queues=2)
params = GenerationParams(temperatures=0.0, compression_ratio_threshold=None, logprob_threshold=None,
                          no_speech_threshold=None, return_timestamps=False)
pipe = D.create_functional_whisper_for_conditional_generation_inference_pipeline(
    dev, repo, params, language=args.language, task="transcribe", batch_size_per_device=1)
g = HOLD["g"]
LAST = {}
_bd = g.processor.batch_decode


def batch_decode(ids, *a, **k):   # remember the ids of the final decode so that the exact token sequence is recorded
    try:
        LAST["ids"] = [int(x) for x in (ids[0].tolist() if hasattr(ids[0], "tolist") else ids[0])]
    except Exception:  # noqa
        LAST["ids"] = None
    return _bd(ids, *a, **k)


g.processor.batch_decode = batch_decode

meta = json.load(open(os.path.join(args.clip_dir, "meta.json")))[:args.limit]
a0, sr0 = sf.read(os.path.join(args.clip_dir, meta[0]["file"]), dtype="float32")
for _ in range(3):
    pipe([(sr0, a0)], stream=False, return_perf_metrics=True)  # warm-up (compile + trace capture)
t_all = time.perf_counter()
with open(args.out_path, "w") as f:
    for i, m in enumerate(meta):
        audio, sr = sf.read(os.path.join(args.clip_dir, m["file"]), dtype="float32")
        LAST.clear()
        t = time.perf_counter()
        out = pipe([(sr, audio)], stream=False, return_perf_metrics=True)
        w = time.perf_counter() - t
        texts, perf = out[0], out[-1]
        text = texts[0] if isinstance(texts, (list, tuple)) else texts
        ids = LAST.get("ids")
        f.write(json.dumps({"file": m["file"], "dur_s": m["dur_s"], "hyp": text, "wall_ms": round(w * 1e3, 1),
                            "enc_ms": round(perf.encoder_s * 1e3, 1), "ttft_ms": round(perf.ttft * 1e3, 1),
                            "tok_per_s": round(perf.decode_throughput, 1),
                            "tokens": len(ids) if ids else None, "ids": ids}, ensure_ascii=False) + "\n")
        f.flush()
        if i % 200 == 0:
            print(f"PROGRESS {cfg} {args.language} {i}/{len(meta)} ids={len(ids) if ids else None} {text[:50]}", flush=True)
print(f"DONE {cfg} {args.language}: {len(meta)} clips in {time.perf_counter()-t_all:.1f} s", flush=True)
ttnn.close_mesh_device(dev)
