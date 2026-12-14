"""Encoder Q/K/V: our program (enc_qkv.QkvK) against tt-metal's linear + nlp_create_qkv_heads, same operands.

  cd /tt && python3 /work/eq_test.py [debug] [ns=2|3] [real=<layer>] [notime] [stress=N] [after]
x [1500, 1280] block-sharded as in the encoder, random weights (8-bit) and bias; reference = float64 on the stored
operands. Time = trace slope of "ops + deallocate their outputs".
"""
import os, sys, time
import numpy as np
import torch
import ttnn

sys.path.insert(0, "/work")
import enc_variants as E
import enc_qkv
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

BF16, BFP8, TILE = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.TILE_LAYOUT
args = sys.argv[1:]
opt = lambda name, default: next((type(default)(a_[len(name) + 1:]) for a_ in args if a_.startswith(name + "=")), default)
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
    S_, D_, H_ = 1500, 1280, 20
    k = dict(E.STOCK); k.update(E.VARIANTS["fast8"][0])
    P = E.ShardPlan(dev, S_, D_, k)
    x = torch.randn(1, 1, S_, D_)
    w = torch.randn(D_, 3 * D_) * 0.03
    b = torch.randn(3 * D_) * 0.3
    real = opt("real", -1)
    if real >= 0:                            # the weights of encoder layer `real` (q | k | v, k without a bias)
        from transformers import WhisperForConditionalGeneration
        a_ = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo").model.encoder.layers[real].self_attn
        w = torch.cat([m.weight.detach().t() for m in (a_.q_proj, a_.k_proj, a_.v_proj)], 1).contiguous()
        b = torch.cat([a_.q_proj.bias.detach(), torch.zeros(D_), a_.v_proj.bias.detach()])
        print(f"RES layer {real}: |w| max {float(w.abs().max()):.3f} rms {float(w.pow(2).mean().sqrt()):.4f}; |b| max {float(b.abs().max()):.3f}", flush=True)
    X = ttnn.from_torch(x, dtype=BF16, layout=TILE, device=dev, memory_config=P.mc)
    W8 = ttnn.from_torch(w.reshape(1, 1, D_, 3 * D_), dtype=BFP8, layout=TILE, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    Bt = ttnn.from_torch(b.reshape(1, 1, 1, -1), dtype=BF16, layout=TILE, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    xq, wq = ttnn.to_torch(X).double().reshape(S_, D_), ttnn.to_torch(W8).double().reshape(D_, 3 * D_)
    bq = ttnn.to_torch(Bt).double().reshape(-1)[:3 * D_]
    heads = lambda t: t.reshape(S_, 3, H_, D_ // H_).permute(1, 2, 0, 3)          # [1500, 3840] -> [3, 20, 1500, 64]
    ref = heads(xq @ wq + bq)
    ref_f = heads(xq @ w.double() + b.double())               # the weights and the bias before any rounding
    cfg = E.kcfg(dev, ttnn.MathFidelity.LoFi, "s32" in args)   # s32: tt-metal's matmul with 32-bit accumulation
    odt = BF16 if "s16out" in args else BFP8                  # s16out: ... and a bfloat16 output

    def stock():
        qkv = ttnn.linear(X, W8, bias=Bt, dtype=odt, memory_config=ttnn.L1_MEMORY_CONFIG, program_config=P.qkv, compute_kernel_config=cfg)
        o = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=H_, num_kv_heads=H_, transpose_k_heads=False,
                                                   memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(qkv)
        return o
    get = lambda ts: torch.stack([ttnn.to_torch(t).double().reshape(H_, S_, D_ // H_) for t in ts])
    ts = stock()
    o_stock = get(ts)
    for t in ts:
        ttnn.deallocate(t)
    gain = lambda o, r: float((o * r).sum() / (r * r).sum()) - 1
    nb = heads(xq @ wq)                                                           # (without the bias, for the gain)
    hb = heads(bq.expand(S_, -1))
    print(f"RES tt-metal Q/K/V (LoFi, 16-bit accumulation) + create_heads: rel.err {rel(o_stock, ref):.5f}, max abs {float((o_stock - ref).abs().max()):.4f}, "
          f"gain {gain(o_stock - hb, nb):+.5f}; q / k / v: " + " / ".join(f"{rel(o_stock[i], ref[i]):.5f}" for i in range(3))
          + f"; vs unrounded weights: rel.err {rel(o_stock, ref_f):.5f}", flush=True)

    K = enc_qkv.QkvK(dev, S_, D_, H_, ns=opt("ns", 3), debug="debug" in args)
    K.begin()
    t0 = time.perf_counter()
    wk = w
    if "r5" in args:                         # weights rounded to the 5 bits the multiplier reads, x's lost 8th bit made up for
        x7 = enc_qkv.top_bits(xq, 7)
        gx = float((x7 * xq).sum() / (xq * xq).sum())
        wk = enc_qkv.round_bits(w.double(), 5).float()
        print(f"RES r5: (x cut to 7 bits would have gain {gx - 1:+.5f};) weights rounded to 5 significant bits: rel {rel(wk.double(), w.double()):.5f}", flush=True)
    wg = K.pack(wk, b, keep=True)
    ws, bs = K.last_q
    print(f"RES weights laid out in {1e3 * (time.perf_counter() - t0):.1f} ms (first call compiles); stored weights = tt-metal's 8-bit ones: "
          f"{bool(torch.equal(ws, wq))}; bias in {enc_qkv.NB} terms vs the float32 bias: rel {rel(bs, b.double()):.2e} (bfloat16: {rel(bq, b.double()):.2e})", flush=True)
    ref_k = heads(xq @ ws + bs)
    emu = heads(enc_qkv.top_bits(xq, 7) @ enc_qkv.top_bits(ws, 5) + bs)         # what one multiplier pass should see
    emu8 = heads(xq @ enc_qkv.top_bits(ws, 5) + bs)                             # ... if it read all 8 bits of x
    rt8 = lambda t: ttnn.to_torch(ttnn.from_torch(t.float().reshape(1, 3 * H_, S_, D_ // H_), dtype=BFP8, layout=TILE)).double().reshape(3, H_, S_, D_ // H_)
    ts = K(X, wg)
    ttnn.synchronize_device(dev)
    got = [ttnn.to_torch(t) for t in ts]
    o = torch.stack([t.double().reshape(H_, S_, D_ // H_) for t in got])
    for t in ts:
        ttnn.deallocate(t)
    print(f"RES our Q/K/V (LoFi, 32-bit accumulation): rel.err {rel(o, ref_k):.5f}, max abs {float((o - ref_k).abs().max()):.4f}, "
          f"gain {gain(o - heads(bs.expand(S_, -1)), heads(xq @ ws)):+.5f}; q / k / v: " + " / ".join(f"{rel(o[i], ref_k[i]):.5f}" for i in range(3))
          + f"; vs tt-metal's output: rel {rel(o, o_stock):.5f}; non-finite {int((~torch.isfinite(o)).sum())}", flush=True)
    print(f"RES   vs all 8 bits of x times 5 bits of the weights: rel {rel(o, emu8):.5f}, gain {gain(o, emu8):+.5f}; that rounded to 8-bit tiles "
          f"on the host: rel {rel(o, rt8(emu8)):.5f}, gain {gain(o, rt8(emu8)):+.5f}; the 7-bit one rounded: rel {rel(o, rt8(emu)):.5f}", flush=True)
    print(f"RES   vs 7 bits of x times 5 bits of the stored weights (host): rel {rel(o, emu):.5f}, gain {gain(o, emu):+.5f}; "
          f"vs unrounded weights: rel.err {rel(o, ref_f):.5f}, gain {gain(o - heads(b.double().expand(S_, -1)), heads(xq @ w.double())):+.5f}", flush=True)
    bad = (~torch.isfinite(o)) | ((o - ref_k).abs() > 0.5)
    if bad.any():
        print(f"RES   large errors in {int(bad.sum())} values; per (q/k/v, head): {bad.sum((2, 3)).tolist()}", flush=True)
        print(f"RES   per tile row (all heads): {bad.reshape(3, H_, S_).any(1).any(0).nonzero().flatten()[:40].tolist()}", flush=True)
    if "after" in args:                      # does our program leave the cores as it found them?
        ts = stock()
        o2 = get(ts)
        for t in ts:
            ttnn.deallocate(t)
        print(f"RES tt-metal again, after ours: same bits as before {bool(torch.equal(o2, o_stock))}", flush=True)
    if "debug" in args:
        t = K.ticks()
        d = ((t[:, 1:10] - t[:, :1]) & 0xFFFFFFFF).float()
        names = ["turn to send", "shard queued", "group 0 usable", "group 1", "group 2", "-", "first sub-block out", "last queued", "end"]
        print("RES ticks since kernel start (mean / max over cores): "
              + ", ".join(f"{n} {float(d[:, i].mean()):.0f}/{float(d[:, i].max()):.0f}" for i, n in enumerate(names) if n != "-"), flush=True)
        marks = torch.cat([t[:, 11:13], t[:, 30:31]], 1)
        if (marks >> 16 == 0xDEAD).any():
            print("RES   TIMEOUT marks:", [(i, [hex(int(v)) for v in marks[i] if int(v) >> 16 == 0xDEAD]) for i in range(t.shape[0]) if (marks[i] >> 16 == 0xDEAD).any()][:12], flush=True)

    def ours():
        for t in K(X, wg):
            ttnn.deallocate(t)

    def theirs():
        for t in stock():
            ttnn.deallocate(t)
    if "notime" not in args:
        print(f"RES time per call: tt-metal linear + create_heads {trace_us(theirs):.1f} us, ours {trace_us(ours):.1f} us", flush=True)
        print(f"RES   again:       tt-metal {trace_us(theirs):.1f} us, ours {trace_us(ours):.1f} us", flush=True)
    stress = opt("stress", 0)
    if stress:
        def four():
            outs = []
            for _ in range(4):
                ts = K(X, wg)
                outs += [ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG) for t in ts]
                for t in ts:
                    ttnn.deallocate(t)
            return outs
        for o_ in four():
            ttnn.deallocate(o_)
        ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        outs = four()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        bad = 0
        for i in range(stress):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            for j, o_ in enumerate(outs):
                bad += not torch.equal(ttnn.to_torch(o_), got[j % 3])
        print(f"RES stress: {stress} x 4 back-to-back calls in a trace, outputs that differ from the eager ones: {bad}", flush=True)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+6])[:1500]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
