"""Encoder "add + layer norm" (enc_addnorm.AddNorm) against tt-metal's add + layer_norm, same operands.

  cd /tt && python3 /work/ean_test.py [debug] [noadd] [dc=F] [gfid=HiFi2] [notime] [stress=N] [after] [split=near|far|none] [whole]
h, o [1500, 1280] block-sharded as in the encoder: rows of different scale, no mean over the model dimension
(dc=F: a per-frame constant of F standard deviations added, as in the unmodified model). References in float64 from
the device's operands: h1 = h + o rounded to bfloat16; x = h1 * rsqrt(mean(h1^2) + eps) from the device's h1; for
tt-metal the layer norm proper (mean removed). r of a frame as the device applied it = <x, h1> / <h1, h1>.
"""
import os, sys, time
import numpy as np
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # (modules next to this file)
import enc_variants as E
import enc_addnorm
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

BF16, TILE = ttnn.bfloat16, ttnn.TILE_LAYOUT
args = sys.argv[1:]
opt = lambda name, d=None, cast=str: next((cast(a_[len(name) + 1:]) for a_ in args if a_.startswith(name + "=")), d)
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
    P = E.ShardPlan(dev, S_, D_, k)
    scale = torch.exp(torch.rand(S_, 1) * 3.5 - 3.0)                 # sigma of a frame: 0.05 .. 1.6
    h = torch.randn(S_, D_) * scale
    h[:, 7] *= 40                                                    # a few large dimensions, as in the model
    h[:, 500] *= 15
    o = torch.randn(S_, D_) * scale * 0.3
    h, o = h - h.mean(1, keepdim=True), o - o.mean(1, keepdim=True)
    dc = opt("dc", 0.0, float)
    if dc:
        h = h + dc * h.std(1, keepdim=True)
    noadd = "noadd" in args
    up = lambda t: ttnn.from_torch(t.reshape(1, 1, S_, D_), dtype=BF16, layout=TILE, device=dev, memory_config=P.mc)
    H, O = up(h), up(o)
    hq, oq = ttnn.to_torch(H).double().reshape(S_, D_), ttnn.to_torch(O).double().reshape(S_, D_)
    g1 = ttnn.from_torch(torch.ones(1, 1, 1, D_), dtype=BF16, layout=TILE, device=dev)
    b0 = ttnn.from_torch(torch.zeros(1, 1, 1, D_), dtype=BF16, layout=TILE, device=dev)
    ln = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)

    def stock(keep=False):
        h1 = H if noadd else ttnn.add(H, O, memory_config=P.mc)
        x = ttnn.layer_norm(h1, weight=g1, bias=b0, memory_config=P.mc, program_config=P.ln_pc, compute_kernel_config=ln)
        if keep:
            return h1, x
        if not noadd:
            ttnn.deallocate(h1)
        ttnn.deallocate(x)

    def report(name, h1d, xd, rms):
        exact = hq if noadd else (hq + oq)
        r16 = exact.to(torch.bfloat16).double()
        d = h1d - exact
        ulp = 2.0 ** (torch.floor(torch.log2(exact.abs().clamp_min(1e-30))) - 7)
        print(f"RES {name}: h1 vs exact sum: values that differ from the nearest bfloat16 {int((h1d != r16).sum())} of {h1d.numel()}, "
              f"max |err| {float((d.abs() / ulp).max()):.2f} ulp, mean signed err {float((d / ulp).mean()):+.4f} ulp, "
              f"mean of a frame / std (median) {float((h1d.mean(1).abs() / h1d.std(1)).median()):.4f}", flush=True)
        mu = h1d.mean(1, keepdim=True)
        if rms:
            r_ref = torch.rsqrt((h1d * h1d).mean(1, keepdim=True) + 1e-5)
            ref = h1d * r_ref
            r_dev = (xd * h1d).sum(1, keepdim=True) / (h1d * h1d).sum(1, keepdim=True)
        else:
            r_ref = torch.rsqrt(h1d.var(1, unbiased=False, keepdim=True) + 1e-5)
            ref = (h1d - mu) * r_ref
            r_dev = (xd * (h1d - mu)).sum(1, keepdim=True) / ((h1d - mu) ** 2).sum(1, keepdim=True)
        e = (r_dev / r_ref - 1).flatten()
        lnref = (h1d - mu) * torch.rsqrt(h1d.var(1, unbiased=False, keepdim=True) + 1e-5)
        print(f"RES {name}: x vs its reference rel {rel(xd, ref):.5f}, max abs {float((xd - ref).abs().max()):.4f}, non-finite {int((~torch.isfinite(xd)).sum())}; "
              f"r of a frame: mean err {float(e.mean())*100:+.4f}%, std {float(e.std())*100:.4f}%, max |err| {float(e.abs().max())*100:.4f}%; "
              f"vs the layer norm proper (mean removed): rel {rel(xd, lnref):.5f}", flush=True)
        bad = (~torch.isfinite(xd) | ((xd - ref).abs() > 0.25))
        if bad.any():
            rows, cols = bad.any(1).nonzero().flatten(), bad.any(0).nonzero().flatten()
            print(f"RES   large errors in {int(bad.sum())} values: rows {rows[:6].tolist()}..{rows[-3:].tolist()} ({len(rows)}), "
                  f"columns {cols[:6].tolist()}..{cols[-3:].tolist()} ({len(cols)})", flush=True)
            blk = [[int(bad[cy * 160:(cy + 1) * 160, cx * 128:(cx + 1) * 128].sum()) for cx in range(10)] for cy in range(10)]
            print("RES   per core (rows = core rows):", blk, flush=True)
            i = int(rows[0])
            print(f"RES   frame {i}: r applied {float(r_dev[i]):.5f}, reference {float(r_ref[i]):.5f}; x[:6] {xd[i, :6].tolist()} ref {ref[i, :6].tolist()}", flush=True)

    rd = lambda t: ttnn.to_torch(t).double().reshape(S_, D_)
    h1s, xs = stock(keep=True)
    s_bits = ttnn.to_torch(xs)
    report("tt-metal", rd(h1s), rd(xs), False)
    if not noadd:
        ttnn.deallocate(h1s)
    ttnn.deallocate(xs)

    K = enc_addnorm.AddNorm(dev, S_, D_, debug="debug" in args, gfid=opt("gfid"), split={"none": None}.get(opt("split", "near"), opt("split", "near")),
                            halves="whole" not in args)
    K.begin()
    t0 = time.perf_counter()
    if noadd:
        x = K(H)
        h1 = H
    else:
        h1, x = K(H, O)
    ttnn.synchronize_device(dev)
    print(f"RES first call {1e3 * (time.perf_counter() - t0):.0f} ms (compiles)", flush=True)
    x_bits, h1_bits = ttnn.to_torch(x), ttnn.to_torch(h1)
    import hashlib
    print(f"RES sha1 of x {hashlib.sha1(x_bits.float().numpy().tobytes()).hexdigest()[:16]}", flush=True)
    report("ours    ", rd(h1), rd(x), True)
    if not noadd:
        ttnn.deallocate(h1)
    ttnn.deallocate(x)
    if "debug" in args:
        t = K.ticks()
        c = ((t[:, 1:8] - t[:, :1]) & 0xFFFFFFFF).float()
        names = ["h1 packed", "G*I packed", "own partial packed", "all slots here", "r packed", "r columns packed", "x packed"]
        print("RES ticks since kernel start (mean / max over cores), compute: "
              + ", ".join(f"{n} {float(c[:, i].mean()):.0f}/{float(c[:, i].max()):.0f}" for i, n in enumerate(names)), flush=True)
        d = ((t[:, 17:22] - t[:, 16:17]) & 0xFFFFFFFF).float()
        names = ["own partial ready", "sends queued", "all tags", "compute done", "end"]
        print("RES   data movement: " + ", ".join(f"{n} {float(d[:, i].mean()):.0f}/{float(d[:, i].max()):.0f}" for i, n in enumerate(names))
              + "; processor 1: go seen / sends queued / end "
              + " / ".join(f"{float(((t[:, 26 + i] - t[:, 16]) & 0xFFFFFFFF).float().mean()):.0f}" for i in (1, 2, 5)), flush=True)
        col = lambda v: [int(q) for q in v.reshape(10, 10).mean(0)]
        print("RES   by core column: processor 0 sends " + str(col(d[:, 1] - d[:, 0])) + ", processor 1 sends "
              + str(col(((t[:, 28] - t[:, 27]) & 0xFFFFFFFF).float())) + ", own ready -> all tags " + str(col(d[:, 2] - d[:, 0])), flush=True)
        print("RES   NoC x of the columns: " + str([K.noc[(cx, 0)].x for cx in range(10)]) + ", NoC y of the rows: " + str([K.noc[(0, cy)].y for cy in range(10)]), flush=True)
        if os.environ.get("XG_PROBE"):
            pr = K.probe().double()
            rel_ = lambda v: torch.where((v - pr[:, 20:21]) % 2**32 > 2**31, (v - pr[:, 20:21]) % 2**32 - 2**32, (v - pr[:, 20:21]) % 2**32)
            cmp_ = rel_(pr[:, 0:10])
            print(f"RES probe (ticks after processor 0's wait starts, mean over cores): slot complete, per slot c: "
                  + " ".join(f"{float(cmp_[:, c].mean()):.0f}" for c in range(10)) + f"; last {float(cmp_.max(1).values.mean()):.0f} / max {float(cmp_.max()):.0f}", flush=True)
        if (t[:, 24] >> 16 == 0xDEAD).any():
            print("RES   TIMEOUT marks:", [(i, hex(int(t[i, 24]))) for i in range(t.shape[0]) if int(t[i, 24]) >> 16 == 0xDEAD][:12], flush=True)
    if "after" in args:                      # does our program leave the cores as it found them?
        h1s, xs = stock(keep=True)
        print(f"RES tt-metal again, after ours: same bits as before {bool(torch.equal(ttnn.to_torch(xs), s_bits))}", flush=True)
        if not noadd:
            ttnn.deallocate(h1s)
        ttnn.deallocate(xs)

    def ours():
        if noadd:
            ttnn.deallocate(K(H))
        else:
            a_, b_ = K(H, O)
            ttnn.deallocate(a_); ttnn.deallocate(b_)

    if "notime" not in args:
        print(f"RES time per call: tt-metal {trace_us(stock):.1f} us, ours {trace_us(ours):.1f} us", flush=True)
        print(f"RES   again:       tt-metal {trace_us(stock):.1f} us, ours {trace_us(ours):.1f} us", flush=True)
    stress = opt("stress", 0, int)
    if stress:
        def four():
            outs = []
            for _ in range(4):
                r_ = K(H) if noadd else K(H, O)
                for t_ in ([r_] if noadd else r_):
                    outs.append(ttnn.to_memory_config(t_, ttnn.DRAM_MEMORY_CONFIG))
                    ttnn.deallocate(t_)
            return outs
        for o_ in four():
            ttnn.deallocate(o_)
        ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        outs = four()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        refs, bad = None, 0
        for i in range(stress):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            got = [ttnn.to_torch(o_) for o_ in outs]
            if refs is None:
                refs = [g.clone() for g in got[:1 if noadd else 2]]
                print(f"RES stress reference vs the eager output: equal {bool(torch.equal(got[-1].reshape(-1), x_bits.reshape(-1)))}", flush=True)
            bad += sum(not torch.equal(g, refs[j % len(refs)]) for j, g in enumerate(got))
        print(f"RES stress: {stress} x 4 back-to-back calls in a trace, outputs that differ from the first: {bad}", flush=True)
    K.end()
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+8])[:2500]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
