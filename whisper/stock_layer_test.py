"""Baseline for sram_layer_test.py: tt-metal's own Whisper decoder layer on the same reference inputs.

cd /tt && python3 /work/stock_layer_test.py <ref.pt> [layer=0] [stock|dec8]
"""
import sys, time
import numpy as np
import torch
import ttnn
from transformers import WhisperForConditionalGeneration
from models.demos.audio.whisper.demo import demo as D
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

ref = torch.load(sys.argv[1])
li = int(sys.argv[2]) if len(sys.argv) > 2 else 0
cfg = sys.argv[3] if len(sys.argv) > 3 else "stock"
hf = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.float32).eval()
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
mapper = ttnn.ReplicateTensorToMesh(dev)
parameters, head, kv, cross = D.init_conditional_generation_tt_model(hf, hf.config, dev, mapper, max_seq_len=512)
lay = parameters.decoder.layers[li]
if cfg == "dec8":
    for h in (lay.self_attn.query_key_value, lay.self_attn.out_proj, lay.encoder_attn.q_proj, lay.encoder_attn.out_proj,
              lay.encoder_attn.key_value, lay.fc1, lay.fc2):
        old = h["weight"]
        h["weight"] = ttnn.typecast(old, ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(old)
kvl, crossl = kv[1][li], cross[1][li]
enc = ttnn.from_torch(ref["enc"].float().reshape(1, 1500, 1280), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
pos = ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, device=dev)
xin, xout = ref[f"in{li}"].float(), ref[f"out{li}"].float()
T = xin.shape[0]


def pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])


def run(t, valid):
    hs = ttnn.from_torch(xin[t].reshape(1, 1, 1280), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1,), t, dtype=torch.int32), dtype=ttnn.int32), pos)
    o = F.decoder_layer(hf.config, hs, None, enc, kv_cache=kvl, current_decode_pos=pos, cross_attn_cache=crossl,
                        cross_attn_cache_valid=valid, parameters=lay)
    r = ttnn.to_torch(o).float().reshape(-1)[:1280]
    ttnn.deallocate(o)
    return r


rows = []
for t in range(T):
    got = run(t, t > 0)
    upd_ref, upd = xout[t] - xin[t], got - xin[t]
    rows.append((pcc(got, xout[t]), pcc(upd, upd_ref), float((got - xout[t]).norm() / upd_ref.norm()), float((got - xout[t]).abs().max())))
r = np.array(rows)
print(f"RES tt-metal decoder layer {li} ({cfg}), {T} positions:")
print(f"RES   output pcc        min {r[:,0].min():.6f} mean {r[:,0].mean():.6f}")
print(f"RES   update pcc        min {r[:,1].min():.5f} mean {r[:,1].mean():.5f}")
print(f"RES   error / |update|  max {r[:,2].max():.4f} mean {r[:,2].mean():.4f}")
print(f"RES   max abs error     {r[:,3].max():.3f}", flush=True)

# time per token for this one layer: slope between traces with 1 and 4 layer calls
hs_fixed = ttnn.from_torch(xin[T - 1].reshape(1, 1, 1280), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)


def trace_time(n, iters=100):
    def body():
        for _ in range(n):
            h2 = ttnn.clone(hs_fixed)
            o = F.decoder_layer(hf.config, h2, None, enc, kv_cache=kvl, current_decode_pos=pos, cross_attn_cache=crossl,
                                cross_attn_cache_valid=True, parameters=lay)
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
    return float(np.median(ts[10:]))


try:
    t1, t4 = trace_time(1), trace_time(4)
    print(f"RES time per token (position {T-1}): {(t4 - t1) / 3 * 1e6:7.1f} us/layer  [1: {t1*1e6:.0f} us, 4: {t4*1e6:.0f} us] (includes one clone of the input)", flush=True)
except Exception as e:  # noqa
    print("ERR timing:", str(e).splitlines()[0][:300], flush=True)
ttnn.close_mesh_device(dev)
