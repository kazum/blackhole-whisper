"""Whisper latency on the Blackhole card using tt-metal's whisper demo pipeline.

usage (inside the container, PYTHONPATH=/tt): python3 tt_whisper.py <hf_repo> <language> <repeats> [clip_dir]
The demo's model allow-list is bypassed so that openai/whisper-large-v3-turbo can be tried.
"""
import json, os, sys, time, statistics as st
import soundfile as sf
import torch
import ttnn
from transformers import AutoFeatureExtractor, AutoProcessor, WhisperForConditionalGeneration

from models.demos.audio.whisper.demo import demo as D
from models.demos.audio.whisper.tt.ttnn_optimized_functional_whisper import (
    WHISPER_L1_SMALL_SIZE,
    WHISPER_TRACE_REGION_SIZE,
)
from models.demos.audio.whisper.tt.whisper_generator import GenerationParams

repo, language, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
clip_dir = sys.argv[4] if len(sys.argv) > 4 else "/work/clips"


def load_ref(model_repo, language, task):  # same as the demo's loader, minus the allow-list
    m = WhisperForConditionalGeneration.from_pretrained(model_repo).to(torch.bfloat16).eval()
    p = AutoProcessor.from_pretrained(model_repo, language=language, task=task)
    fe = AutoFeatureExtractor.from_pretrained(model_repo)
    return m, m.config, p, fe


D.load_conditional_generation_ref_model = load_ref

dev = ttnn.open_mesh_device(
    ttnn.MeshShape(1, 1),
    l1_small_size=WHISPER_L1_SMALL_SIZE,
    trace_region_size=WHISPER_TRACE_REGION_SIZE,
    num_command_queues=2,
)
params = GenerationParams(
    temperatures=0.0, compression_ratio_threshold=None, logprob_threshold=None, no_speech_threshold=None,
    return_timestamps=False,
)
t0 = time.perf_counter()
pipe = D.create_functional_whisper_for_conditional_generation_inference_pipeline(
    dev, repo, params, language=language, task="transcribe", batch_size_per_device=1
)
tok = AutoProcessor.from_pretrained(repo).tokenizer
print(f"MODEL {repo} loaded in {time.perf_counter()-t0:.1f}s", flush=True)

meta = json.load(open(os.path.join(clip_dir, "meta.json")))
for m in meta:
    audio, sr = sf.read(os.path.join(clip_dir, m["file"]), dtype="float32")
    walls, ttfts, encs, feats, tps, text = [], [], [], [], [], ""
    for i in range(N + 2):
        t = time.perf_counter()
        out = pipe([(sr, audio)], stream=False, return_perf_metrics=True)
        w = time.perf_counter() - t
        texts, perf = out[0], out[-1]
        text = texts[0] if isinstance(texts, (list, tuple)) else texts
        if i >= 2:
            walls.append(w * 1e3)
            ttfts.append(perf.ttft * 1e3)
            encs.append(getattr(perf, "encoder_s", 0) * 1e3)
            feats.append(getattr(perf, "feature_extract_s", 0) * 1e3)
            tps.append(perf.decode_throughput)
    walls.sort()
    ntok = len(tok(text, add_special_tokens=False).input_ids)
    print("RESULT " + json.dumps({
        "dur_s": m["dur_s"], "tokens": ntok,
        "wall_p50_ms": round(st.median(walls), 1), "wall_min_ms": round(walls[0], 1), "wall_max_ms": round(walls[-1], 1),
        "feat_ms": round(st.median(feats), 1), "enc_ms": round(st.median(encs), 1), "ttft_ms": round(st.median(ttfts), 1),
        "tok_per_s": round(st.median(tps), 1), "hyp": text,
    }, ensure_ascii=False), flush=True)
ttnn.close_mesh_device(dev)
