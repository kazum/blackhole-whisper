"""Encoder fc1: our program (enc_fc1.Fc1K) against tt-metal's fc1 of the `fast8` encoder, same operands.

  cd /tt && python3 /work/fc1_test.py [debug] [nogelu] [slow] [swap] [xdelay=<ticks>] [fid=lofi r5 ref16] [r7|p8]
x [1500, 1280] block-sharded as in the encoder, random weights (8-bit) and bias; reference = float64 on the stored
operands with PyTorch's (erf) GELU. Time = trace slope of "op + deallocate its output".
"""
import os, sys, time
import numpy as np
import torch
import ttnn

sys.path.insert(0, "/work")
import enc_variants as E
import enc_fc1
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

BF16, BFP8, TILE = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.TILE_LAYOUT
args = sys.argv[1:]
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=64 << 20)
rel = lambda a, b: float((a - b).norm() / b.norm())


def trace_us(fn, reps=(10, 30), iters=15):
    fn(); ttnn.synchronize_device(dev)
    out = []
    for r in reps:
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(r):
            fn()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.synchronize_device(dev)
        ts = []
        for _ in range(iters):
            t = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append(time.perf_counter() - t)
        ttnn.release_trace(dev, tid)
        out.append(float(np.median(ts)))
    return (out[1] - out[0]) / (reps[1] - reps[0]) * 1e6


try:
    torch.manual_seed(0)
    S_, D_ = 1500, 1280
    k = dict(E.STOCK); k.update(E.VARIANTS["fast8"][0])
    gelu = "nogelu" not in args
    if not gelu:
        k["fc1_act"] = False
    P = E.ShardPlan(dev, S_, D_, k)
    x = torch.randn(1, 1, S_, D_)
    w = torch.randn(1, 1, D_, 4 * D_) * 0.03
    b = torch.randn(4 * D_) * 0.3
    real = next((int(a_[5:]) for a_ in args if a_.startswith("real=")), None)
    if real is not None:                     # the weights of encoder layer `real`
        from transformers import WhisperForConditionalGeneration
        l_ = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo").model.encoder.layers[real]
        w, b = l_.fc1.weight.detach().t().contiguous().reshape(1, 1, D_, 4 * D_), l_.fc1.bias.detach().clone()
        print(f"RES layer {real}: |w| max {float(w.abs().max()):.3f} rms {float(w.pow(2).mean().sqrt()):.4f} zeros {int((w == 0).sum())}; "
              f"|b| max {float(b.abs().max()):.3f} min {float(b.abs().min()):.2e}", flush=True)
    X = ttnn.from_torch(x, dtype=BF16, layout=TILE, device=dev, memory_config=P.mc)
    W16 = ttnn.from_torch(w, dtype=BF16, layout=TILE, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    W8 = ttnn.typecast(W16, BFP8)
    Bt = ttnn.from_torch(b.reshape(1, 1, 1, -1), dtype=BF16, layout=TILE, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    xq, wq = ttnn.to_torch(X).double().reshape(S_, D_), ttnn.to_torch(W8).double().reshape(D_, 4 * D_)
    bq = ttnn.to_torch(Bt).double().reshape(-1)[:4 * D_]
    wgain = next((float(a_[6:]) for a_ in args if a_.startswith("wgain=")), 1.0)
    if "ref16" in args or wgain != 1.0:      # reference from the 16-bit weights: 8-bit rounding counts as error for both
        wq = ttnn.to_torch(W16).double().reshape(D_, 4 * D_)
    W8k = W8
    if wgain != 1.0:                         # our program gets weights scaled before the 8-bit rounding
        W8k = ttnn.from_torch(ttnn.to_torch(W16).float() * wgain, dtype=BFP8, layout=TILE, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        h8 = ttnn.from_torch(ttnn.to_torch(W16).float(), dtype=BFP8, layout=TILE, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        print(f"RES 8-bit rounding on the host = typecast on the device: {bool(torch.equal(ttnn.to_torch(h8), ttnn.to_torch(W8)))}", flush=True)
        ttnn.deallocate(h8)
    if "r5" in args:                         # our program gets weights rounded to 5 significant bits (for fid=lofi: the bits one pass reads)
        import enc_qkv
        W8k = ttnn.from_torch(enc_qkv.round_bits(ttnn.to_torch(W16), 5).float(), dtype=BFP8, layout=TILE, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pre = xq @ wq + bq
    ref = torch.nn.functional.gelu(pre) if gelu else pre
    fid = {"hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3, "hifi4": ttnn.MathFidelity.HiFi4, "lofi": ttnn.MathFidelity.LoFi}[
        next((a_[4:] for a_ in args if a_.startswith("fid=")), "hifi2")]
    sfid = {"hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3, "hifi4": ttnn.MathFidelity.HiFi4}[
        next((a_[5:] for a_ in args if a_.startswith("sfid=")), "hifi2")]
    # gain: least-squares slope of the output against the reference, bias removed when there is no activation
    # (1 = unbiased; < 1 = the products are systematically too small)
    gain = lambda o: float(((o - (0 if gelu else bq)) * (ref - (0 if gelu else bq))).sum() / ((ref - (0 if gelu else bq)) ** 2).sum())
    ref_stock = ref
    cfg = E.kcfg(dev, sfid, "s32" in args)
    stock = lambda: ttnn.linear(X, W8, bias=Bt, dtype=BF16, memory_config=P.mc_ffn, program_config=P.fc1, compute_kernel_config=cfg)
    ys = stock()
    o_stock = ttnn.to_torch(ys).double().reshape(S_, 4 * D_)
    ttnn.deallocate(ys)
    print(f"RES tt-metal fc1 ({'tanh GELU' if gelu else 'no activation'}, {sfid}, {'32' if 's32' in args else '16'}-bit accumulation): rel.err {rel(o_stock, ref):.5f}, max abs {float((o_stock - ref).abs().max()):.4f}, gain {gain(o_stock) - 1:+.5f}", flush=True)

    chain = next((int(a_[6:]) for a_ in args if a_.startswith("chain=")), 1)
    wchain = next((int(a_[7:]) for a_ in args if a_.startswith("wchain=")), 1)
    ns = next((int(a_[3:]) for a_ in args if a_.startswith("ns=")), 2)
    SW = "swap" in args                      # operands change sides (weights rounded to 8 bits in the other orientation)
    K = enc_fc1.Fc1K(dev, S_, D_, fast_gelu="slow" not in args, r7="p8" if "p8" in args else "r7" in args, gelu=gelu, debug="debug" in args, chain=chain, wchain=wchain, ns=ns, fid=fid,
                     swap=SW, swap_loop="swaploop" in args, xdelay=next((int(a_[7:]) for a_ in args if a_.startswith("xdelay=")), 0))
    K.begin()
    t0 = time.perf_counter()
    if SW:
        w16 = ttnn.to_torch(W16).double().reshape(D_, 4 * D_)
        wg = K.pack_swap(w16.float(), bq.float(), keep=True)
        ws, bs = K.last_q
        g_ = lambda q: float((q * w16).sum() / (w16 * w16).sum()) - 1
        w8d = ttnn.to_torch(W8).double().reshape(D_, 4 * D_)
        print(f"RES 8-bit rounding of the weights vs the 16-bit ones: stored for the swap rel {rel(ws, w16):.5f} gain {g_(ws):+.5f}; "
              f"typecast on the device rel {rel(w8d, w16):.5f} gain {g_(w8d):+.5f}; bias rel {rel(bs, bq):.2e}", flush=True)
        if "ref16" not in args:
            pre = xq @ ws + bs
            ref = torch.nn.functional.gelu(pre) if gelu else pre
    else:
        wg = K.pack(W8k, bq.float())
    print(f"RES weights laid out in {1e3 * (time.perf_counter() - t0):.1f} ms (first call compiles)", flush=True)
    y = K(X, wg)
    ttnn.synchronize_device(dev)
    got_bits = ttnn.to_torch(y)
    o = got_bits.double().reshape(S_, 4 * D_)
    ttnn.deallocate(y)
    print(f"RES our fc1 ({fid}): rel.err {rel(o, ref):.5f}, max abs {float((o - ref).abs().max()):.4f}, gain {gain(o) - 1:+.5f}; vs tt-metal's output: rel {rel(o, o_stock):.5f}", flush=True)
    if "after" in args:                      # does our program leave the cores as it found them?
        ys = stock()
        o2 = ttnn.to_torch(ys).double().reshape(S_, 4 * D_)
        ttnn.deallocate(ys)
        print(f"RES tt-metal fc1 again, after ours: same bits as before {bool(torch.equal(o2, o_stock))}, rel.err {rel(o2, ref_stock):.5f}, "
              f"non-finite {int((~torch.isfinite(o2)).sum())}", flush=True)
    print(f"RES our output: non-finite {int((~torch.isfinite(o)).sum())}", flush=True)
    bad = (~torch.isfinite(o) | ((o - ref).abs() > 0.5)).reshape(S_, 4 * D_)
    if bad.any():
        rows, cols = bad.any(1).nonzero().flatten(), bad.any(0).nonzero().flatten()
        print(f"RES   large errors in {int(bad.sum())} values: rows {rows[:6].tolist()}..{rows[-3:].tolist()} ({len(rows)}), "
              f"columns {cols[:6].tolist()}..{cols[-3:].tolist()} ({len(cols)})", flush=True)
        tr, tc = bad.reshape(S_, 160, 32).any(2), None
        blk = torch.zeros(10, 10, dtype=torch.int64)
        for cy in range(10):
            for cx in range(10):
                blk[cy, cx] = int(bad[cy * 160:(cy + 1) * 160, cx * 512:(cx + 1) * 512].sum())
        print("RES   per core (rows = core rows):", blk.tolist(), flush=True)
    if "debug" in args:
        t = K.ticks()
        d = ((t[:, 1:11] - t[:, :1]) & 0xFFFFFFFF).float()
        names = ["turn to send", "shard queued", "group 0 weights here", "group 0 usable (x complete)", "group 1", "group 2", "group 3",
                 "end", "compute past group 0", "past group 1"]
        print("RES ticks since kernel start (mean / max over cores): "
              + ", ".join(f"{n} {float(d[:, i].mean()):.0f}/{float(d[:, i].max()):.0f}" for i, n in enumerate(names)), flush=True)
        print("RES   'turn to send' by core column (mean over rows): " + str([int(v) for v in d[:, 0].reshape(10, 10).mean(0)]), flush=True)
        print("RES   'group 0 usable' by core row (mean over columns):  " + str([int(v) for v in d[:, 3].reshape(10, 10).mean(1)]), flush=True)
        w = ((t[:, 17:29] - t[:, 16:17]) & 0xFFFFFFFF).float().reshape(10, 10, 4, 3)        # [cy, cx, slot, (read, turn, queued)]
        print("RES   weights (other processor), mean over columns, by core row: own piece of slot 0 read "
              + str([int(v) for v in w[:, :, 0, 0].mean(1)]) + "; turn for slot 0 " + str([int(v) for v in w[:, :, 0, 1].mean(1)]), flush=True)
        print("RES   weights: last piece queued, groups 0..3 (mean / max over columns): "
              + ", ".join(f"{float(w[9, :, g, 2].mean()):.0f}/{float(w[9, :, g, 2].max()):.0f}" for g in range(4))
              + "; own piece read, groups 0..3 (mean over cores): " + ", ".join(f"{float(w[:, :, g, 0].mean()):.0f}" for g in range(4)), flush=True)
        marks = torch.cat([t[:, 11:13], t[:, 30:31]], 1)
        if (marks >> 16 == 0xDEAD).any():
            print("RES   TIMEOUT marks:", [(i, [hex(int(v)) for v in marks[i] if int(v) >> 16 == 0xDEAD]) for i in range(t.shape[0]) if (marks[i] >> 16 == 0xDEAD).any()][:12], flush=True)

    def ours():
        ttnn.deallocate(K(X, wg))

    def theirs():
        ttnn.deallocate(stock())
    if "notime" not in args:
        print(f"RES time per fc1: tt-metal {trace_us(theirs):.1f} us, ours {trace_us(ours):.1f} us", flush=True)
        print(f"RES   again:      tt-metal {trace_us(theirs):.1f} us, ours {trace_us(ours):.1f} us", flush=True)
    stress = next((int(a_[7:]) for a_ in args if a_.startswith("stress=")), 0)
    if stress:
        # races in the tag / flow-control protocol would show as run-to-run differences: 4 calls back to back in one
        # trace (as the encoder issues them), every output kept and compared bit for bit with the first one
        def four():
            outs = []
            for _ in range(4):
                y = K(X, wg)
                outs.append(ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG))
                ttnn.deallocate(y)
            return outs
        for o in four():
            ttnn.deallocate(o)
        ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        outs = four()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ref, bad = None, 0
        for i in range(stress):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            for o in outs:
                t = ttnn.to_torch(o)
                if ref is None:
                    ref = t.clone()
                    print(f"RES stress reference vs the eager output: equal {bool(torch.equal(ref.reshape(-1), got_bits.reshape(-1)))}", flush=True)
                elif not torch.equal(t, ref):
                    bad += 1
        print(f"RES stress: {stress} x 4 back-to-back calls in a trace, outputs that differ from the first: {bad}", flush=True)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+6])[:1500]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
