"""One SRAM-resident decoder layer on real weights: agreement with PyTorch at every position, then time per token.

python3 sram_layer_test.py <ref.pt> [layer=0] [key=value ...]   (opts: split_fc2=1 h_dtype=bfp8 mm_fidelity=hifi4
                                                                 self_chunk=N cross_chunk=N kv_dtype=bf16)
"""
import sys, time
import numpy as np
import torch
import ttnn
from transformers import WhisperForConditionalGeneration
import sram_decoder as S

ref = torch.load(sys.argv[1])
li = int(sys.argv[2]) if len(sys.argv) > 2 else 0
opts = {}
for a in sys.argv[3:]:
    k, v = a.split("=")
    opts[k] = {"bfp8": S.BFP8, "bf16": S.BF16, "hifi4": ttnn.MathFidelity.HiFi4, "hifi2": ttnn.MathFidelity.HiFi2,
               "lofi": ttnn.MathFidelity.LoFi}.get(v, int(v) if v.isdigit() else v)
if "split_fc2" in opts:
    opts["split_fc2"] = bool(opts["split_fc2"])
sd = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.float32).state_dict()
c = torch.zeros(S.DM)
for i in range(li + 1):
    f = S.fold_layer(sd, i, c)
    c = f["c"][3]
print("INFO |c| after layer", li, "max", float(c.abs().max()), "| weights/core MB",
      sum(f[k].numel() for k in ("w_qkv", "w_o", "w_cq", "w_co", "w_fc1", "w_fc2")) / 1024 * 1088 / 20 / 1e6, flush=True)

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=0, trace_region_size=32 << 20)
try:
    ring = S.Ring(dev)
    L = S.SramLayer(dev, ring, f, opts)
    L.set_encoder(ref["enc"].float())
    xin, xout = ref[f"in{li}"].float(), ref[f"out{li}"].float()
    T = xin.shape[0]
    pos = ttnn.from_torch(torch.zeros(S.H, dtype=torch.int32), dtype=ttnn.int32, device=dev)

    def set_pos(t):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((S.H,), t, dtype=torch.int32), dtype=ttnn.int32), pos)

    def pcc(a, b):
        return float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])

    rows = []
    for t in range(T):
        s = L.new_stream(xin[t]); set_pos(t)
        L.ops = 0
        L.step(s, pos)
        got = L.read_stream(s)
        ttnn.deallocate(s)
        upd_ref, upd = xout[t] - xin[t], got - xin[t]
        rows.append((pcc(got, xout[t]), pcc(upd, upd_ref), float((got - xout[t]).norm() / upd_ref.norm()),
                     float((got - xout[t]).abs().max()), float(xout[t].abs().max())))
    r = np.array(rows)
    print(f"RES agreement over {T} positions (layer {li}, {L.ops} device ops/token, opts {sys.argv[3:]}):", flush=True)
    print(f"RES   output pcc        min {r[:,0].min():.6f} mean {r[:,0].mean():.6f}")
    print(f"RES   update pcc        min {r[:,1].min():.5f} mean {r[:,1].mean():.5f}   (update = layer output - layer input)")
    print(f"RES   error / |update|  max {r[:,2].max():.4f} mean {r[:,2].mean():.4f}")
    print(f"RES   max abs error     {r[:,3].max():.3f}  (largest |x| {r[:,4].max():.1f}; bfloat16 keeps 8 bits)", flush=True)

    # --- time per token: slope between traces holding 1 and 4 steps ---
    stream = L.new_stream(xin[T - 1])

    def trace_time(n, iters=200):
        def run():
            for _ in range(n):
                L.step(stream, pos)
        run(); ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        run()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ts = []
        for _ in range(iters + 20):
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append(time.perf_counter() - t0)
        ttnn.release_trace(dev, tid)
        return float(np.median(ts[20:]))

    for p in (T - 1, 200):
        set_pos(p)
        t1, t4 = trace_time(1), trace_time(4)
        print(f"RES time per token, self-attention position {p:3d}: {(t4 - t1) / 3 * 1e6:7.1f} us/layer  [1 step {t1*1e6:.0f} us, 4 steps {t4*1e6:.0f} us]", flush=True)
except Exception as e:  # noqa
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "Out of Memory" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+5])[:900]}", flush=True)
    import traceback
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
