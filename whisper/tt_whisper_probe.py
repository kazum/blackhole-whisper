"""Whisper turbo on Blackhole: (1) batch 1 vs 2 scaling, (2) per-op time breakdown of encoder and decoder.

Run inside the container (PYTHONPATH=/tt): python3 tt_whisper_probe.py [hf_repo]
The breakdown runs the model eagerly (no trace) and waits for the device after every op, so
absolute times are higher than in the traced path; use it for proportions and op counts.
"""
import collections, json, os, sys, time, types, statistics as st
import soundfile as sf
import torch
import ttnn
from transformers import AutoFeatureExtractor, AutoProcessor, WhisperForConditionalGeneration

from models.demos.audio.whisper.demo import demo as D
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F
from models.demos.audio.whisper.tt import whisper_generator as G
from models.demos.audio.whisper.tt.whisper_generator import GenerationParams

repo = sys.argv[1] if len(sys.argv) > 1 else "openai/whisper-large-v3-turbo"
CLIPS = "/work/clips"


def load_ref(model_repo, language, task):
    m = WhisperForConditionalGeneration.from_pretrained(model_repo).to(torch.bfloat16).eval()
    return m, m.config, AutoProcessor.from_pretrained(model_repo, language=language, task=task), \
        AutoFeatureExtractor.from_pretrained(model_repo)


D.load_conditional_generation_ref_model = load_ref
HOLD = {}
_WG = D.WhisperGenerator


def WG(**kw):
    HOLD["g"] = _WG(**kw)
    return HOLD["g"]


D.WhisperGenerator = WG

dev = ttnn.open_mesh_device(
    ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE,
    num_command_queues=2,
)
greedy = GenerationParams(temperatures=0.0, compression_ratio_threshold=None, logprob_threshold=None,
                          no_speech_threshold=None, return_timestamps=False)
pipe = D.create_functional_whisper_for_conditional_generation_inference_pipeline(
    dev, repo, greedy, language="ja", task="transcribe", batch_size_per_device=2)
g = HOLD["g"]
tok = AutoProcessor.from_pretrained(repo).tokenizer
meta = {m["file"]: m for m in json.load(open(f"{CLIPS}/meta.json"))}


def clip(name):
    a, sr = sf.read(f"{CLIPS}/{name}", dtype="float32")
    return sr, a


# ---------------- (1) batch scaling ----------------
for name in ("c5.flac", "c6.flac"):
    for B in (1, 2):
        batch = [clip(name)] * B
        walls, encs, ttfts, tps = [], [], [], []
        for i in range(7):
            t = time.perf_counter()
            out = pipe(batch, stream=False, return_perf_metrics=True)
            w = time.perf_counter() - t
            if i >= 2:
                p = out[-1]
                walls.append(w * 1e3); encs.append(p.encoder_s * 1e3); ttfts.append(p.ttft * 1e3); tps.append(p.decode_throughput)
        ntok = len(tok(out[0][0], add_special_tokens=False).input_ids)
        print("BATCH " + json.dumps({"clip_s": meta[name]["dur_s"], "batch": B, "tokens_per_item": ntok,
              "wall_ms": round(st.median(walls), 1), "enc_ms": round(st.median(encs), 1),
              "ttft_ms": round(st.median(ttfts), 1), "tok_per_s_per_user": round(st.median(tps), 1)}), flush=True)

# ---------------- (2) per-op breakdown (eager, sync after every op) ----------------
STATS = collections.defaultdict(list)
PHASE = ["other"]
SEQ = [None]
CALLS = collections.Counter()
SKIP_PREFIX = ("create_", "get_", "is_", "init_", "synchronize", "set_", "num_", "has_")


def timed(fn, name):
    def w(*a, **k):
        t = time.perf_counter()
        r = fn(*a, **k)
        ttnn.synchronize_device(dev)
        dt = time.perf_counter() - t
        STATS[(PHASE[0], name)].append(dt)
        if SEQ[0] is not None:
            SEQ[0].append((name, dt))
        return r
    return w


class Prof:
    def __init__(self, real, prefix=""):
        self.__dict__.update(_r=real, _p=prefix, _c={})

    def __getattr__(self, n):
        if n in self._c:
            return self._c[n]
        v = getattr(self._r, n)
        if isinstance(v, types.ModuleType) or n in ("transformer", "experimental"):
            out = Prof(v, self._p + n + ".")
        elif callable(v) and not isinstance(v, type) and n[0].islower() and not n.startswith(SKIP_PREFIX):
            out = timed(v, self._p + n)
        else:
            out = v
        self._c[n] = out
        return out


def phase_wrap(fn, phase, seq_key=None):
    def w(*a, **k):
        old, PHASE[0] = PHASE[0], phase
        CALLS[phase] += 1
        first = seq_key is not None and seq_key not in HOLD
        if first:
            SEQ[0] = []
        try:
            return fn(*a, **k)
        finally:
            PHASE[0] = old
            if first:
                HOLD[seq_key], SEQ[0] = SEQ[0], None
    return w


def install():
    F.ttnn = Prof(ttnn)
    G.ttnn = Prof(ttnn)
    for n in ("__add__", "__radd__", "__matmul__", "__mul__", "__rmul__", "__sub__"):
        o = getattr(ttnn.Tensor, n, None)
        if o is not None:
            try:
                setattr(ttnn.Tensor, n, timed(o, "Tensor." + n))
            except Exception as e:  # noqa
                print("could not wrap", n, e)
    F.preprocess_encoder_inputs = phase_wrap(F.preprocess_encoder_inputs, "enc_pre")
    F.encoder = phase_wrap(F.encoder, "enc")
    F.encoder_layer = phase_wrap(F.encoder_layer, "enc", "enc_layer_seq")
    F.decoder = phase_wrap(F.decoder, "dec")
    F.decoder_layer = phase_wrap(F.decoder_layer, "dec", "dec_layer_seq")


def report(phase, per=1, title=""):
    rows = [(n, len(v), sum(v) * 1e3) for (p, n), v in STATS.items() if p == phase]
    tot = sum(r[2] for r in rows)
    print(f"PROFILE {title}: total {tot/per:.2f} ms, {sum(r[1] for r in rows)/per:.0f} ops (per {per} call(s))")
    for n, c, t in sorted(rows, key=lambda r: -r[2])[:14]:
        print(f"PROFILE   {n:55s} n={c/per:6.1f}  {t/per:8.3f} ms  {100*t/tot:5.1f}%")


g.enable_encoder_trace = False
sampled = GenerationParams(temperatures=0.2, compression_ratio_threshold=None, logprob_threshold=None,
                           no_speech_threshold=None, return_timestamps=False)
batch = [clip("c5.flac")]
pipe(batch, stream=False, return_perf_metrics=True, generation_params_override=sampled)  # eager warm-up (compiles)
install()
t = time.perf_counter()
for _ in range(200):
    ttnn.synchronize_device(dev)
print(f"PROFILE idle synchronize_device cost: {(time.perf_counter()-t)/200*1e6:.1f} us")
pipe(batch, stream=False, return_perf_metrics=True, generation_params_override=sampled)  # discard: first proxied run
STATS.clear(); CALLS.clear(); HOLD.pop("enc_layer_seq", None); HOLD.pop("dec_layer_seq", None)
out = pipe(batch, stream=False, return_perf_metrics=True, generation_params_override=sampled)
nlay_e, nlay_d = g.config.encoder_layers, g.config.decoder_layers
print("PROFILE calls:", dict(CALLS), "encoder_layers", nlay_e, "decoder_layers", nlay_d)
report("enc_pre", 1, "encoder input (conv stem)")
report("enc", 1, "encoder stack (32 layers)")
nsteps = max(1, CALLS["dec"] // (nlay_d + 1))
report("dec", nsteps, f"decoder per call ({nsteps} decoder() calls)")
report("other", 1, "outside encoder/decoder (whole request)")
for key in ("enc_layer_seq", "dec_layer_seq"):
    s = HOLD.get(key, [])
    print(f"PROFILE {key}: {len(s)} ops, {sum(d for _, d in s)*1e3:.3f} ms")
    print("PROFILE   " + " | ".join(f"{n.split('.')[-1]}:{d*1e6:.0f}us" for n, d in s))
ttnn.close_mesh_device(dev)
