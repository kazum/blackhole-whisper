"""Encoder self-attention: our two programs (enc_qkv.QkvS + enc_sdpa.SdpaK) against tt-metal's path as the encoder
runs it today (enc_qkv.QkvK + scaled_dot_product_attention with merged heads), on a real layer.

  cd /tt && python3 /work/esd_test.py [layer=16] [debug] [notime] [c=48] [fv=lofi|hifi2] [parts] [stress=N]
x = the float model's normalized input of the layer's attention for clip 0 (bfloat16, block-sharded as in the
encoder), weights rounded to 5 significant bits as in the encoder. Reference: float64 softmax attention on the stored
x with the UNROUNDED weights ("float"), and with the rounded ones.
  parts   read back Q and the K / V arenas of every core and compare them with the host's
"""
import os
import json, os, sys, time
import numpy as np
import soundfile as sf
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # (modules next to this file)
import enc_variants as E
import enc_qkv, enc_sdpa
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

BF16, BFP8, TILE = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.TILE_LAYOUT
args = sys.argv[1:]
opt = lambda name, default: next((type(default)(a_[len(name) + 1:]) for a_ in args if a_.startswith(name + "=")), default)
LAYER = opt("layer", 16)
rel = lambda a, b: float((a - b).norm() / b.norm())
gain = lambda a, b: float((a * b).sum() / (b * b).sum()) - 1

from transformers import WhisperForConditionalGeneration, WhisperProcessor
REPO = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(REPO)
hf = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).eval()
lay = hf.model.encoder.layers[LAYER]
m0 = json.load(open("/work/fleurs_ja/meta.json"))[0]
audio, _ = sf.read(os.path.join("/work/fleurs_ja", m0["file"]), dtype="float32")
with torch.no_grad():
    hs = hf.model.encoder(proc(audio, sampling_rate=16000, return_tensors="pt").input_features, output_hidden_states=True).hidden_states
    x = lay.self_attn_layer_norm(hs[LAYER])[0]                                   # [1500, 1280]
a_ = lay.self_attn
S_, D_, H_ = 1500, 1280, 20
w = torch.cat([m.weight.detach().t() for m in (a_.q_proj, a_.k_proj, a_.v_proj)], 1).contiguous()     # [1280, 3840]
b = torch.cat([a_.q_proj.bias.detach(), torch.zeros(D_), a_.v_proj.bias.detach()])

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=64 << 20)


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


def attention(xq, wq, bq):
    """float64: x [1500, 1280], weights [1280, 3840] (q | k | v, q without the scale) -> [1500, 1280]"""
    qkv = (xq @ wq + bq).reshape(S_, 3, H_, D_ // H_).permute(1, 2, 0, 3)        # [3, 20, 1500, 64]
    p = torch.softmax(qkv[0] * 0.125 @ qkv[1].transpose(-1, -2), -1)
    return (p @ qkv[2]).permute(1, 0, 2).reshape(S_, D_), qkv


try:
    k = dict(E.STOCK); k.update(E.VARIANTS["fast9"][0])
    P = E.ShardPlan(dev, S_, D_, k)
    X = ttnn.from_torch(x.reshape(1, 1, S_, D_), dtype=BF16, layout=TILE, device=dev, memory_config=P.mc)
    xq = ttnn.to_torch(X).double().reshape(S_, D_)
    w5 = enc_qkv.round_bits(w.double(), 5)
    true, _ = attention(xq, w.double(), b.double())
    ref5, qkv5 = attention(xq, w5, b.double())
    print(f"RES layer {LAYER}: exact attention with the weights rounded to 5 bits vs the unrounded ones: rel {rel(ref5, true):.5f} gain {gain(ref5, true):+.5f}", flush=True)

    # ---- tt-metal's path as in fast9: our Q/K/V program writing pages, tt-metal's attention with merged heads
    KQ = enc_qkv.QkvK(dev, S_, D_, H_)
    KQ.begin()
    wg = KQ.pack(w5.float(), b)
    g = dev.compute_with_storage_grid_size()
    sd_cfg, sd_pc = E.kcfg(dev, k["sdpa_fid"], k["sdpa_fp32"], approx=k["exp_approx"]), E._sdpa_pc(g, k)

    def stock():
        q, kk, v = KQ(X, wg)
        o = ttnn.transformer.scaled_dot_product_attention(q, kk, v, scale=0.125, attn_mask=None, is_causal=False, program_config=sd_pc,
                                                          compute_kernel_config=sd_cfg, memory_config=ttnn.L1_MEMORY_CONFIG,
                                                          output_concat_heads=True)
        for t in (q, kk, v):
            ttnn.deallocate(t)
        return o
    o = stock()
    o_stock = ttnn.to_torch(o).double().reshape(-1, D_)[:S_]
    print(f"RES tt-metal's attention ({o.dtype}): vs float {rel(o_stock, true):.5f} gain {gain(o_stock, true):+.5f}; vs the rounded weights "
          f"{rel(o_stock, ref5):.5f}; non-finite {int((~torch.isfinite(o_stock)).sum())}", flush=True)
    ttnn.deallocate(o)

    # ---- ours
    KS = enc_qkv.QkvS(dev, S_, D_, H_, debug="debug" in args)
    KS.tg = KQ.tg                                             # (the same state tensor)
    SD = enc_sdpa.SdpaK(dev, S_, D_, H_, c=opt("c", 48.0), fv=opt("fv", "lofi"))
    ws = w5.clone()
    ws[:, :D_] *= 0.125                                       # the scale in q's weights and bias
    bs = b.double().clone()
    bs[:D_] *= 0.125
    wgs = KS.pack(ws.float(), bs.float())
    # "pre": V's and Q's weights in the slot that outlives the programs (enc_fc1.Pre); "fetch": V's weights are
    # fetched into it by a program of its own before every call (in the encoder: by the previous layer's fc1 program)
    PRE = None
    if "pre" in args:
        import enc_fc1
        PRE = enc_fc1.Pre(dev)
        PRE.begin()
        fetch_prog = ttnn.ProgramDescriptor(kernels=enc_fc1.prefetch_kernels(PRE, wgs, KS.tg.buffer_address(), enc_qkv.T_W, enc_qkv.T_ONE,
                                                                             KS.noc, KS.r), semaphores=[], cbs=[])
    def KSc(X_, w_):
        if PRE is not None and "fetch" in args:
            ttnn.generic_op([PRE.t, w_], fetch_prog)
        return KS(X_, w_, pre=PRE)
    q, ka, va = KSc(X, wgs)
    ttnn.synchronize_device(dev)
    def show_ticks(tag):
        t = KS.ticks()
        io, wk = t[:, :16], t[:, 16:]
        bad = (io[:, 11] != 0) | (io[:, 12] != 0) | (wk[:, 14] != 0)
        us = lambda i, j=0: ((io[:, i] - io[:, j]) & 0xFFFFFFFF).float() / 1350.0
        uw = lambda i: ((wk[:, i] - io[:, 0]) & 0xFFFFFFFF).float() / 1350.0
        mm = lambda v: f"{v.median():.1f} / {v.max():.1f}"
        print(f"RES io ticks {tag} (us after start, median / max over cores): own x queued {mm(us(2))}; groups usable {mm(us(3))}, {mm(us(4))}, "
              f"{mm(us(5))}; V queued {mm(us(13))}; K packed {mm(us(14))}; compute done {mm(us(10))}; all in {mm(us(8))}; end {us(9).max():.1f}; "
              f"weight kernel: pieces read {mm(uw(1))}, {mm(uw(4))}, {mm(uw(7))}; queued {mm(uw(3))}, {mm(uw(6))}, {mm(uw(9))}; K queued {mm(uw(10))}; marks {int(bad.sum())}: {[hex(int(v)) for v in io[bad][:, 11:13].flatten()[:8]]}", flush=True)
        late = us(10).reshape(10, 10)
        print(f"RES   compute done per core row (median over the row): {' '.join(f'{v:.1f}' for v in late.median(1).values)}; per core column: "
              f"{' '.join(f'{v:.1f}' for v in late.median(0).values)}", flush=True)
    if "debug" in args:
        show_ticks("first call")
    if "parts" in args:
        mt = KS.mt
        qd = ttnn.to_torch(q).double().reshape(100, 2, 5, 32, 2, 32)            # [core, h, m, r, c, col]
        kd = ttnn.to_torch(ka).double().reshape(100, 2, 2, 32, mt, 32)          # [core, h, c, r, k, col]
        vd = ttnn.to_torch(va).double().reshape(100, mt, 32, 5, 32)             # [core, k, r, j, col]: j = 3h + c, 2 = ones
        pad = mt * 32 - S_
        padk = lambda t: torch.nn.functional.pad(t, (0, 0, 0, pad))
        eq, ek, ev, e1 = [], [], [], []
        for cy in range(10):
            for cx in range(10):
                c = cy * 10 + cx
                mr = KS.m_rows[cy]
                for h in range(2):
                    hd = 2 * cx + h
                    rq = padk(qkv5[0][hd] * 0.125)[cy * 160:cy * 160 + mr * 32].reshape(mr, 32, 2, 32)
                    gq = qd[c, h, :mr]
                    n = min(mr * 32, S_ - cy * 160)                                     # real query rows
                    eq.append(rel(gq.reshape(-1, 2, 32)[:n], rq.reshape(-1, 2, 32)[:n]))
                    rk = padk(qkv5[1][hd]).reshape(mt, 32, 2, 32)
                    gk = kd[c, h].permute(2, 1, 0, 3)                                    # [k, r, c, col]
                    ek.append(rel(gk.reshape(-1, 2, 32)[:S_], rk.reshape(-1, 2, 32)[:S_]))
                    rv = padk(enc_qkv.round_bits(qkv5[2][hd], 5)).reshape(mt, 32, 2, 32)
                    gv = vd[c][:, :, 3 * h:3 * h + 2]
                    ev.append(rel(gv.reshape(-1, 2, 32), rv.reshape(-1, 2, 32)))
                    one = torch.ones(mt * 32)
                    one[S_:] = 0
                    e1.append(float((vd[c][:, :, 2] - one.reshape(mt, 32, 1)).abs().max()))
        f = lambda v: f"median {np.median(v):.5f} max {np.max(v):.5f} (core {int(np.argmax(v)) // 2})"
        print(f"RES parts (per core and head, rel. error vs the host's values): Q {f(eq)}; K arena {f(ek)}; V arena (vs rounded to 5 bits) {f(ev)}; "
              f"ones: max abs deviation {np.max(e1):.3g}", flush=True)
    out = SD(q, ka, va, P.mc)
    ttnn.synchronize_device(dev)
    o_ours = ttnn.to_torch(out).double().reshape(-1, D_)[:S_]
    bad = ~torch.isfinite(o_ours)
    o_ours = torch.nan_to_num(o_ours, nan=0.0, posinf=0.0, neginf=0.0)
    for t in (q, ka, va, out):
        ttnn.deallocate(t)
    per_core = (o_ours - true).reshape(10, 150, 10, 128).norm(dim=(1, 3)) / true.reshape(10, 150, 10, 128).norm(dim=(1, 3))
    print(f"RES ours ({out.dtype}): vs float {rel(o_ours, true):.5f} gain {gain(o_ours, true):+.5f}; vs the rounded weights {rel(o_ours, ref5):.5f}; "
          f"vs tt-metal's {rel(o_ours, o_stock):.5f}; non-finite {int(bad.sum())}; worst core share {float(per_core.max()):.4f} "
          f"(row, col) {divmod(int(per_core.argmax()), 10)}", flush=True)

    def ours():
        q, ka, va = KSc(X, wgs)
        o = SD(q, ka, va, P.mc)
        for t in (q, ka, va):
            ttnn.deallocate(t)
        return o

    if "op" in args:
        # ---- the attention and out_proj in one launch (enc_sdpa.SdpaO) against the attention program + tt-metal's linear
        SO = enc_sdpa.SdpaO(dev, S_, D_, H_, c=opt("c", 48.0), fv=opt("fv", "lofi"), debug="debug" in args)
        SO.tg = KQ.tg
        wo5 = enc_qkv.round_bits(a_.out_proj.weight.detach().t().double(), 5)      # [in, out]
        bo = a_.out_proj.bias.detach().double()
        wgo = SO.pack(wo5.float(), bo.float(), keep=True)
        Wo = ttnn.from_torch(wo5.float().reshape(1, 1, D_, D_), dtype=ttnn.bfloat8_b, layout=TILE, device=dev)
        Bo = ttnn.from_torch(bo.float().reshape(1, 1, 1, D_), dtype=BF16, layout=TILE, device=dev)
        lo = E.kcfg(dev, ttnn.MathFidelity.LoFi, True)

        def two():
            a2 = ours()
            o = ttnn.linear(a2, Wo, bias=Bo, dtype=BF16, memory_config=P.mc, program_config=P.out_proj_s, compute_kernel_config=lo)
            ttnn.deallocate(a2)
            return o

        def one():
            q, ka, va = KSc(X, wgs)
            o = SO(q, ka, va, P.mc, wgo)
            for t in (q, ka, va):
                ttnn.deallocate(t)
            return o
        get = lambda t: torch.nan_to_num(ttnn.to_torch(t).double().reshape(-1, D_)[:S_], nan=0.0, posinf=0.0, neginf=0.0)
        t2 = two(); o2 = get(t2); ttnn.deallocate(t2)
        t1 = one(); ttnn.synchronize_device(dev); o1 = get(t1); ttnn.deallocate(t1)
        exact = o_ours @ SO.last[0] + SO.last[1]                # out_proj of the device's attention output, stored weights
        full = true @ a_.out_proj.weight.detach().t().double() + bo                # the float layer's attention update
        pc = (o1 - o2).reshape(10, 150, 10, 128).norm(dim=(1, 3)) / o2.reshape(10, 150, 10, 128).norm(dim=(1, 3))
        print(f"RES out_proj: one launch vs two programs {rel(o1, o2):.5f} (worst core share {float(pc.max()):.5f} at (row, col) "
              f"{divmod(int(pc.argmax()), 10)}); vs the exact projection of the device's attention output: one launch {rel(o1, exact):.5f} "
              f"gain {gain(o1, exact):+.5f}, two programs {rel(o2, exact):.5f} gain {gain(o2, exact):+.5f}; vs the float layer's update: "
              f"one {rel(o1, full):.5f}, two {rel(o2, full):.5f}", flush=True)
        if "debug" in args:
            t = SO.ticks()
            io, wk = t[:, :16], t[:, 16:]
            us = lambda i: ((io[:, i] - io[:, 0]) & 0xFFFFFFFF).float() / 1350.0
            uw = lambda i: ((wk[:, i] - io[:, 0]) & 0xFFFFFFFF).float() / 1350.0
            mm = lambda v: f"{v.median():.1f} / {v.max():.1f}"
            full_rows = torch.tensor([KS.m_rows[c // 10] == 5 for c in range(100)])
            f5 = lambda v: mm(v[full_rows])
            bad = (io[:, 11] != 0) | (wk[:, 14] != 0)
            print(f"RES io ticks (us after start, median / max over the cores with 5 rows): rows packed {', '.join(f5(us(1 + m)) for m in range(5))}; "
                  f"rows complete {', '.join(f5(us(6 + m)) for m in range(5))}; weights in {mm(us(13))}; end {mm(us(12))}; weight kernel: piece read "
                  f"{mm(uw(1))}, queued {mm(uw(3))}; marks {int(bad.sum())}: {[hex(int(v)) for v in io[bad][:, 11].flatten()[:8]]}", flush=True)
        n = opt("stress", 0)
        if n:
            import hashlib
            sha = set()
            for i in range(n):
                o = one()
                sha.add(hashlib.sha1(ttnn.to_torch(o).float().numpy().tobytes()).hexdigest())
                ttnn.deallocate(o)
            print(f"RES stress (one launch): {n} calls, {len(sha)} distinct outputs {sorted(sha)[:3]}", flush=True)
        if "notime" not in args:
            t_two = trace_us(lambda: ttnn.deallocate(two()))
            t_one = trace_us(lambda: ttnn.deallocate(one()))
            t_att = trace_us(lambda: ttnn.deallocate(ours()))
            print(f"RES time per call: Q/K/V + attention {t_att:.1f} us; + out_proj as a second program {t_two:.1f} us (out_proj {t_two - t_att:.1f}); "
                  f"attention and out_proj in one launch {t_one:.1f} us (out_proj {t_one - t_att:.1f})", flush=True)
        args = [a for a in args if not a.startswith("stress")] + ["notime"]
    n = opt("stress", 0)
    if n:
        sha = set()
        import hashlib
        for i in range(n):
            o = ours()
            sha.add(hashlib.sha1(ttnn.to_torch(o).float().numpy().tobytes()).hexdigest())
            ttnn.deallocate(o)
        print(f"RES stress: {n} calls, {len(sha)} distinct outputs {sorted(sha)[:3]}", flush=True)
        if "debug" in args:
            show_ticks("after the stress calls")
    if "notime" not in args:
        def qk_only():
            for t in KSc(X, wgs):
                ttnn.deallocate(t)
        t_s = trace_us(lambda: ttnn.deallocate(stock()))
        t_o = trace_us(lambda: ttnn.deallocate(ours()))
        t_q = trace_us(qk_only)
        if "debug" in args:
            t = KS.ticks()
            g = t[:, 27:29].float() / 1350.0
            e9 = ((t[:, 9] - t[:, 0]) & 0xFFFFFFFF).float() / 1350.0
            print(f"RES Q/K/V back to back, on the cores (us): start to start {g[:, 0].mean():.2f} / {g[:, 0].max():.2f}; processor 0's last "
                  f"statement after its start {e9.mean():.2f} / {e9.max():.2f}; from there to the next start {g[:, 1].mean():.2f} / "
                  f"min {g[:, 1].min():.2f} / max {g[:, 1].max():.2f}", flush=True)
            show_ticks("last call of the Q/K/V timing trace")
            # Does the dispatcher's traffic for the NEXT program (its binaries, arguments, launch message: written
            # while this one runs) slow this one down? Durations on the cores of the last call of a trace (nothing
            # follows it) and of the one before it, back to back and with a small idle program between the calls.
            DMc = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default,
                                                    noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
            HERE_ = os.path.dirname(os.path.abspath(__file__))
            spin = ttnn.ProgramDescriptor(kernels=[ttnn.KernelDescriptor(
                kernel_source=f"{HERE_}/kernels/empty_dm.cpp", core_ranges=KS.r.cores, compile_time_args=[], named_compile_time_args=[],
                defines=[("SPIN", "27000")], config=DMc)], semaphores=[], cbs=[])
            def durations(fn, n=12, iters=8):
                fn(); ttnn.synchronize_device(dev)
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                for _ in range(n):
                    fn()
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                last, prev = [], []
                for _ in range(iters):
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                    t = KS.ticks()
                    last.append(float((((t[:, 9] - t[:, 0]) & 0xFFFFFFFF).float() / 1350.0).max()))
                    prev.append(float(((t[:, 27] - t[:, 28]).float() / 1350.0).max()))
                ttnn.release_trace(dev, tid)
                f = lambda v: f"{np.median(v):.1f} ({min(v):.1f} .. {max(v):.1f})"
                return f"last call {f(last)}, the call before it {f(prev)}"
            def spread(fn, n=12, iters=40):
                """which stamp moves from call to call: max over cores of every stamp, over the last calls of `iters` traces"""
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                for _ in range(n):
                    fn()
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                rows, slow_rows = [], []
                for _ in range(iters):
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                    t = KS.ticks()
                    io, wk = t[:, :16], t[:, 16:]
                    us = lambda i: ((io[:, i] - io[:, 0]) & 0xFFFFFFFF).float() / 1350.0
                    uw = lambda i: ((wk[:, i] - io[:, 0]) & 0xFFFFFFFF).float() / 1350.0
                    rows.append([float(v.max()) for v in (us(2), uw(1), uw(3), us(3), uw(4), uw(6), us(4), uw(7), uw(9), us(5), us(13),
                                                          us(14), uw(10), us(10), us(9))])
                    # the core that ends last: its own stamps
                    j = int(us(9).argmax())
                    slow_rows.append([float(v[j]) for v in (us(6), us(7), us(15), us(3), uw(13), us(4), uw(15), us(5), us(10), us(13),
                                                             us(14), us(8), us(9))] + [j])
                ttnn.release_trace(dev, tid)
                sa = np.array(slow_rows)
                snames = ["x slots 0..A here", "0..B here", "all x here", "group 0 usable (token)", "compute starts group 0",
                          "group 1 usable", "compute starts group 1", "group 2 usable", "compute done", "V queued", "K packed",
                          "all in", "end"]
                print(f"RES Q/K/V stamps of the core that ends last (us, median over {iters} calls; A, B = {os.environ.get('EQ_DBG_A', '6')}, "
                      f"{os.environ.get('EQ_DBG_B', '8')}): " + "; ".join(f"{nm} {v:.2f}" for nm, v in zip(snames, np.median(sa[:, :-1], 0)))
                      + f"; cores {sorted(set(int(v) for v in sa[:, -1]))[:8]}", flush=True)
                x0 = ((t[:, 6:8] - t[:, :1]) & 0xFFFFFFFF).float() / 1350.0
                xa = ((t[:, 15:16] - t[:, :1]) & 0xFFFFFFFF).float() / 1350.0
                c0 = ((t[:, 29:30] - t[:, :1]) & 0xFFFFFFFF).float() / 1350.0
                print(f"RES   last call, all cores (median / max): x 0..A {x0[:, 0].median():.2f} / {x0[:, 0].max():.2f}; 0..B "
                      f"{x0[:, 1].median():.2f} / {x0[:, 1].max():.2f}; all x {xa.median():.2f} / {xa.max():.2f}; compute starts group 0 "
                      f"{c0.median():.2f} / {c0.max():.2f}", flush=True)
                a = np.array(rows)
                names = ["x queued", "piece 0 read", "piece 0 queued", "group 0 usable", "piece 1 read", "piece 1 queued", "group 1 usable",
                         "piece 2 read", "piece 2 queued", "group 2 usable", "V queued", "K packed", "K queued", "compute done", "end"]
                order = np.argsort(a[:, -1])
                fast, slow = a[order[:iters // 4]].mean(0), a[order[-(iters // 4):]].mean(0)
                print("RES Q/K/V stamps of the slowest core (us), mean of the fastest quarter of the calls -> of the slowest quarter: "
                      + "; ".join(f"{nm} {f:.1f} -> {sl:.1f}" for nm, f, sl in zip(names, fast, slow)), flush=True)
                print(f"RES   end over {iters} calls: min {a[:, -1].min():.1f} median {np.median(a[:, -1]):.1f} max {a[:, -1].max():.1f}", flush=True)
            spread(qk_only)
            def with_spin():
                qk_only()
                ttnn.generic_op([KS.tg, KS.tg], spin)
            print(f"RES Q/K/V start to processor 0's last statement, slowest core, us, median (range) of 8 traces: back to back: "
                  f"{durations(qk_only)}; with a 20-us idle program after each call: {durations(with_spin)}", flush=True)
        t_q0 = trace_us(lambda: [ttnn.deallocate(t) for t in KQ(X, wg)])
        print(f"RES time per call: tt-metal path (Q/K/V {t_q0:.1f} + attention) {t_s:.1f} us; ours {t_o:.1f} us (Q/K/V {t_q:.1f} + attention {t_o - t_q:.1f})", flush=True)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = [l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l][:6] or lines[:4]
    print(f"ERR {type(e).__name__}: {' | '.join(msg)[:1800]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
