"""Baseline for sram_decoder_test.py: tt-metal's own 4 decoder layers + final norm + LM head on the same reference.

cd /tt && python3 /work/stock_decoder_test.py <ref.pt> <keep.json> [stock|dec8] [fp32acc]
"""
import json, sys, time
import numpy as np
import torch
import ttnn
from transformers import WhisperForConditionalGeneration
from models.demos.audio.whisper.demo import demo as D
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

ref = torch.load(sys.argv[1])
keep = json.load(open(sys.argv[2]))
cfg = sys.argv[3] if len(sys.argv) > 3 else "stock"
if "fp32acc" in sys.argv[4:]:       # 32-bit accumulation in the matmuls that use the FFN config (tt-metal ships 16-bit)
    F.WHISPER_FFN_MATMUL_COMPUTE_KERNEL_CONFIG = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    cfg_note = " + fp32 accumulation"
else:
    cfg_note = ""
hf = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.float32).eval()
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
parameters, head, kv, cross = D.init_conditional_generation_tt_model(hf, hf.config, dev, ttnn.ReplicateTensorToMesh(dev), max_seq_len=512)
if cfg == "dec8":
    for lay in parameters.decoder.layers:
        for h in (lay.self_attn.query_key_value, lay.self_attn.out_proj, lay.encoder_attn.q_proj, lay.encoder_attn.out_proj,
                  lay.encoder_attn.key_value, lay.fc1, lay.fc2):
            old = h["weight"]
            h["weight"] = ttnn.typecast(old, ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(old)
    nh = ttnn.typecast(head, ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG); ttnn.deallocate(head); head = nh
enc = ttnn.from_torch(ref["enc"].float().reshape(1, 1500, 1280), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
pos = ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, device=dev)
xin, xout, ids = ref["in0"].float(), ref["out3"].float(), ref["ids"]
ref_logits = ref["logits"].float()[:, keep]
T = xin.shape[0]
hi4 = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4)


def pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])


def layers(hs, valid):
    for i, lay in enumerate(parameters.decoder.layers):
        hs = F.decoder_layer(hf.config, hs, None, enc, kv_cache=kv[1][i], current_decode_pos=pos, cross_attn_cache=cross[1][i],
                             cross_attn_cache_valid=valid, parameters=lay)
    return hs


def tail(hs):
    y = ttnn.layer_norm(hs, weight=parameters.decoder.layer_norm.weight, bias=parameters.decoder.layer_norm.bias, compute_kernel_config=hi4)
    return y @ head


rows, same_ref, same_next = [], 0, 0
for t in range(T):
    hs = ttnn.from_torch(xin[t].reshape(1, 1, 1280), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1,), t, dtype=torch.int32), dtype=ttnn.int32), pos)
    hs = layers(hs, t > 0)
    got = ttnn.to_torch(hs).float().reshape(-1)[:1280]
    lg = ttnn.to_torch(tail(hs)).float().reshape(-1)[:51866][keep]
    tok, rtok = keep[int(lg.argmax())], keep[int(ref_logits[t].argmax())]
    same_ref += tok == rtok
    if t + 1 < T:
        same_next += tok == ids[t + 1]
    rows.append((pcc(got, xout[t]), float((got - xout[t]).norm() / (xout[t] - xin[t]).norm()), pcc(lg, ref_logits[t]), float((lg - ref_logits[t]).abs().max())))
r = np.array(rows)
print(f"RES tt-metal decoder ({cfg}{cfg_note}), {T} positions:")
print(f"RES   next token = PyTorch argmax (same vocabulary): {same_ref}/{T}; = greedy transcript token: {same_next}/{T-1}")
print(f"RES   final hidden state: pcc min {r[:,0].min():.5f} mean {r[:,0].mean():.5f}; error / |change over 4 layers| mean {r[:,1].mean():.4f} max {r[:,1].max():.4f}")
print(f"RES   logits: pcc min {r[:,2].min():.5f} mean {r[:,2].mean():.5f}; max abs error {r[:,3].max():.3f}", flush=True)
hs_fixed = ttnn.from_torch(xin[T - 1].reshape(1, 1, 1280), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)


def trace_time(n, iters=60):
    def body():
        for _ in range(n):
            o = tail(layers(ttnn.clone(hs_fixed), True))
            ttnn.deallocate(o)
    body(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    body()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(iters + 10):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append(time.perf_counter() - t0)
    ttnn.release_trace(dev, tid)
    return float(np.median(ts[10:])), float(np.percentile(ts[10:], 99))


try:
    (t1, p1), (t3, _) = trace_time(1), trace_time(3)
    print(f"RES time per token (position {T-1}): {(t3 - t1) / 2 * 1e6:7.1f} us (4 layers + final norm + full-vocabulary matmul) [1 token: median {t1*1e6:.0f} us, p99 {p1*1e6:.0f} us]", flush=True)
except Exception as e:  # noqa
    print("ERR timing:", str(e).splitlines()[0][:300], flush=True)
ttnn.close_mesh_device(dev)
