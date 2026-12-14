"""All 4 decoder layers + final norm + vocabulary table, weights resident in SRAM: agreement with PyTorch and time/token.

python3 sram_decoder_test.py <ref.pt> <keep.json> [key=value ...]
"""
import json, sys, time
import numpy as np
import torch
import ttnn
from transformers import WhisperForConditionalGeneration
import sram_decoder as S

ref = torch.load(sys.argv[1])
keep = json.load(open(sys.argv[2]))
opts = {}
for a in sys.argv[3:]:
    k, v = a.split("=")
    opts[k] = {"bfp8": S.BFP8, "bf16": S.BF16, "hifi4": ttnn.MathFidelity.HiFi4, "hifi2": ttnn.MathFidelity.HiFi2,
               "lofi": ttnn.MathFidelity.LoFi}.get(v, int(v) if v.isdigit() else v)
sd = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.float32).state_dict()
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=0, trace_region_size=64 << 20)


def pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])


try:
    dec = S.SramDecoder(dev, sd, keep, opts)
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    print(f"INFO arena {dec.arena.size} B/core, used per ring {[r.cursor for r in dec.rings]}, free L1 per core "
          f"{mv.total_bytes_free_per_bank}, table {len(keep)} tokens -> {dec.n_table} columns", flush=True)
    dec.set_encoder(ref["enc"].float())
    if "xlast" in opts:      # cross attention over encoder frames 0..xlast only
        for l in dec.layers:
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((S.H,), int(opts["xlast"]), dtype=torch.int32), dtype=ttnn.int32), l.pos_x)
    xin, xout, ids = ref["in0"].float(), ref["out3"].float(), ref["ids"]
    ref_logits = ref["logits"].float()[:, keep]
    T = xin.shape[0]
    pos = ttnn.from_torch(torch.zeros(S.H, dtype=torch.int32), dtype=ttnn.int32, device=dev)

    def set_pos(t):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((S.H,), t, dtype=torch.int32), dtype=ttnn.int32), pos)

    rows, same_ref, same_next, margins = [], 0, 0, []
    for t in range(T):
        s = dec.layers[0].new_stream(xin[t]); set_pos(t)
        s, logits = dec.step(s, pos)
        got = dec.layers[-1].read_stream(s)
        lg = ttnn.to_torch(logits).float().reshape(-1, dec.n_table)[0][:len(keep)]
        ttnn.deallocate(s); ttnn.deallocate(logits)
        tok, rtok = keep[int(lg.argmax())], keep[int(ref_logits[t].argmax())]
        same_ref += tok == rtok
        if t + 1 < T:
            same_next += tok == ids[t + 1]
        top2 = ref_logits[t].topk(2).values
        margins.append(float(top2[0] - top2[1]))
        rows.append((pcc(got, xout[t]), float((got - xout[t]).norm() / (xout[t] - xin[t]).norm()), pcc(lg, ref_logits[t]),
                     float((lg - ref_logits[t]).abs().max())))
    r = np.array(rows)
    print(f"RES full decoder, {T} positions, {dec.ops} device ops/token, opts {sys.argv[3:]}:")
    print(f"RES   next token = PyTorch argmax (same vocabulary): {same_ref}/{T}; = greedy transcript token: {same_next}/{T-1}")
    print(f"RES   final hidden state: pcc min {r[:,0].min():.5f} mean {r[:,0].mean():.5f}; error / |change over 4 layers| mean {r[:,1].mean():.4f} max {r[:,1].max():.4f}")
    print(f"RES   logits: pcc min {r[:,2].min():.5f} mean {r[:,2].mean():.5f}; max abs error {r[:,3].max():.3f} (PyTorch top-1 margin: min {min(margins):.2f}, median {np.median(margins):.2f})", flush=True)

    stream0 = dec.layers[0].new_stream(xin[T - 1])

    def trace_time(n, iters=150):
        def run():
            for _ in range(n):
                s = ttnn.reshard(stream0, dec.rings[0].ws(S.D))     # fresh copy of the input stream (2 us)
                s, lg = dec.step(s, pos)
                ttnn.deallocate(s); ttnn.deallocate(lg)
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
        return float(np.median(ts[20:])), float(np.percentile(ts[20:], 99))

    for p in (T - 1, 200):
        set_pos(p)
        (t1, p1), (t3, _) = trace_time(1), trace_time(3)
        print(f"RES time per token, position {p:3d}: {(t3 - t1) / 2 * 1e6:7.1f} us (4 layers + final norm + vocabulary matmul)  "
              f"[trace of 1 token: median {t1*1e6:.0f} us, p99 {p1*1e6:.0f} us; 3 tokens: {t3*1e6:.0f} us]", flush=True)
except Exception as e:  # noqa
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "Out of Memory" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+5])[:900]}", flush=True)
    import traceback
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-5:], flush=True)
ttnn.close_mesh_device(dev)
