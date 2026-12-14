"""Encoder "add + layer norm + fc1" as one launch (enc_fc1.Fc1K.fused) against the two programs it joins
(enc_addnorm.AddNorm, then enc_fc1.Fc1K), same operands: the outputs have to be the same bits.

  cd /tt && python3 /work/efn_test.py [debug] [notime] [stress=N] [lofi] [r7|p8]
h, o [1500, 1280] block-sharded as in the encoder, random 8-bit weights and bias for fc1 (operands swapped, as the
encoder uses it). Time = trace slope of "op(s) + deallocate the outputs".
"""
import hashlib, os, sys, time
import numpy as np
import torch
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # (modules next to this file)
import enc_variants as E
import enc_fc1
import enc_addnorm
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

BF16, TILE = ttnn.bfloat16, ttnn.TILE_LAYOUT
args = sys.argv[1:]
opt = lambda name, d=None, cast=str: next((cast(a_[len(name) + 1:]) for a_ in args if a_.startswith(name + "=")), d)
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE, trace_region_size=64 << 20)
sha = lambda t: hashlib.sha1(t.float().numpy().tobytes()).hexdigest()[:16]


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
    up = lambda t: ttnn.from_torch(t.reshape(1, 1, S_, D_), dtype=BF16, layout=TILE, device=dev, memory_config=P.mc)
    H, O = up(h), up(o)
    w = torch.randn(D_, 4 * D_) * 0.03
    b = torch.randn(4 * D_) * 0.1

    dbg = "debug" in args
    A = enc_addnorm.AddNorm(dev, S_, D_, debug=dbg)
    lofi = "lofi" in args                    # ONE multiplier pass, x @ W, weights rounded to the 5 bits it reads
    if lofi:
        import enc_qkv
        K = enc_fc1.Fc1K(dev, S_, D_, debug=dbg, swap=False, fid=ttnn.MathFidelity.LoFi, r7="p8" if "p8" in args else "r7" in args,
                         ns=opt("ns", 2, int))
    else:
        K = enc_fc1.Fc1K(dev, S_, D_, debug=dbg, swap=True, r7="p8" if "p8" in args else "r7" in args)
    A.begin(); K.begin()
    if lofi:
        w8 = ttnn.from_torch(enc_qkv.round_bits(w, 5).float().reshape(1, 1, D_, 4 * D_), dtype=ttnn.bfloat8_b, layout=TILE, device=dev,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
        wg = K.pack(w8, b)
        ttnn.deallocate(w8)
    else:
        wg = K.pack_swap(w, b)

    PRE = None

    def two(keep=False):
        if PRE is not None:                                      # (the two-program reference needs the slot's L1)
            PRE.end()
        h1, x = A(H, O)
        y = K(x, wg)
        ttnn.deallocate(x)
        if keep:
            return h1, y
        ttnn.deallocate(h1); ttnn.deallocate(y)

    # "pre": fc1's first weight group in the slot that outlives the programs (enc_fc1.Pre); "fetch": fetched into it by
    # a program of its own before every fused call (in the encoder: by the attention program); "tail": the fused
    # program fetches group 0 of a second weight tensor into the slot when it is done with its own (in the encoder:
    # the next layer's Q/K/V weights), with the tags in a state tensor of that program's layout.
    NXT, wg2 = None, None
    if "pre" in args:
        PRE = enc_fc1.Pre(dev)
        fetch_prog = lambda: ttnn.ProgramDescriptor(kernels=enc_fc1.prefetch_kernels(
            PRE, wg, K.tg.buffer_address(), enc_fc1.T_W, enc_fc1.T_ONE, K.noc, K.r), semaphores=[], cbs=[])
        if "tail" in args:
            w2 = ttnn.from_torch(enc_qkv.round_bits(torch.randn(D_, 4 * D_) * 0.03, 5).float().reshape(1, 1, D_, 4 * D_),
                                 dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            wg2 = K.pack(w2, b)
            ttnn.deallocate(w2)
            TG2 = ttnn.from_torch(torch.zeros(1, K.r.n, 1, enc_fc1.TG_WORDS + 512, dtype=torch.int32), dtype=ttnn.uint32,
                                  layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=K.r.hs(enc_fc1.TG_WORDS + 512, 1))
            NXT = (wg2, TG2.buffer_address(), enc_fc1.T_W)

    def one(keep=False):
        if PRE is not None:
            PRE.begin()
        if PRE is not None and "fetch" in args:
            ttnn.generic_op([PRE.t, wg], fetch_prog())
        h1, y = K.fused(H, O, wg, A, pre=PRE, nxt=NXT)
        if keep:
            return h1, y
        ttnn.deallocate(h1); ttnn.deallocate(y)

    def check_tail():
        """after a fused call with "tail": every core's slot holds group 0 of wg2 (the 10 pieces of its column), its
        word says so, and the 10 tags are set"""
        ttnn.synchronize_device(dev)
        n, SL, PC = K.r.n, enc_fc1.SLOT, enc_fc1.PIECE
        pre = ttnn.to_torch(PRE.t).to(torch.int64).reshape(n, -1) & 0xFFFFFFFF
        src = ttnn.to_torch(wg2).to(torch.int64).reshape(-1, PC // 4) & 0xFFFFFFFF
        bad = 0
        for i, c in enumerate(K.r.core_list):
            for cy in range(enc_fc1.NY):
                ln = (SL - cy * PC if cy == enc_fc1.NY - 1 else PC) // 4
                bad += int((pre[i, cy * PC // 4:cy * PC // 4 + ln] != src[cy * enc_fc1.NX + c.x, :ln]).any())
        own = set(PRE.owners())
        tags = ttnn.to_torch(TG2).to(torch.int64).reshape(n, -1)[:, enc_fc1.T_W // 4:enc_fc1.T_W // 4 + 4 * enc_fc1.NY:4]
        print(f"RES tail fetch: pieces of the slot that differ from the weights' group 0: {bad} of {n * enc_fc1.NY}; the slots' words "
              f"{[hex(v) for v in own]} (expected {hex(enc_fc1.Pre.wid(wg2))}); tags set on all cores {bool((tags == enc_fc1.Pre.wid(wg2)).all())}", flush=True)

    def bits(fn):
        h1, y = fn(True)
        ttnn.synchronize_device(dev)
        out = ttnn.to_torch(h1), ttnn.to_torch(y)
        ttnn.deallocate(h1); ttnn.deallocate(y)
        return out

    h1_2, y_2 = bits(two)
    print(f"RES two programs: sha1 of h1 {sha(h1_2)}, of y {sha(y_2)}; y non-finite {int((~torch.isfinite(y_2.float())).sum())}, "
          f"mean |y| {float(y_2.float().abs().mean()):.4f}", flush=True)
    t0 = time.perf_counter()
    h1_1, y_1 = bits(one)
    print(f"RES first fused call {1e3 * (time.perf_counter() - t0):.0f} ms (compiles)", flush=True)
    dy = (y_1.float() - y_2.float()).abs()
    print(f"RES fused:        sha1 of h1 {sha(h1_1)}, of y {sha(y_1)}; h1 equal {bool(torch.equal(h1_1, h1_2))}, y equal {bool(torch.equal(y_1, y_2))}"
          f" (values that differ {int((dy > 0).sum())} of {dy.numel()}, max |diff| {float(dy.max()):.4f})", flush=True)
    if not torch.equal(y_1, y_2):
        bad = (dy.reshape(S_, 4 * D_) > 0)
        rows = bad.any(1).nonzero().flatten()
        cols = bad.any(0).nonzero().flatten()
        print(f"RES   differing rows {rows[:6].tolist()}..{rows[-3:].tolist()} ({len(rows)}), columns {cols[:6].tolist()}..{cols[-3:].tolist()} ({len(cols)})", flush=True)
        blk = torch.zeros(10, 10, dtype=torch.int64)
        for cy in range(10):
            for cx in range(10):
                blk[cy, cx] = int(bad[cy * 160:(cy + 1) * 160, cx * 512:(cx + 1) * 512].sum())
        print("RES   per core (rows = core rows):", blk.tolist(), flush=True)
    def show(tag):
        print(f"RES stamps {tag}", flush=True)
        e = A.ticks()                                            # the add + norm part's stamps (and the compute kernel's)
        f = K.ticks()                                            # fc1's data movement
        c = ((e[:, 1:12] - e[:, :1]) & 0xFFFFFFFF).float()
        names = ["h1 packed", "G*I packed", "own partial packed", "all slots here", "r packed", "r columns packed", "x packed",
                 "group 0 started", "group 1", "group 2", "group 3"]
        print("RES ticks since kernel start (mean / max over cores), compute: "
              + ", ".join(f"{n} {float(c[:, i].mean()):.0f}/{float(c[:, i].max()):.0f}" for i, n in enumerate(names)), flush=True)
        d = ((f[:, 1:11] - f[:, :1]) & 0xFFFFFFFF).float()
        names = ["turn to send x", "x queued", "group 0 weights here", "group 0 usable (x complete)", "group 1", "group 2", "group 3",
                 "end", "compute past group 0", "past group 1"]
        print("RES   processor 0: " + ", ".join(f"{n} {float(d[:, i].mean()):.0f}/{float(d[:, i].max()):.0f}" for i, n in enumerate(names)), flush=True)
        x0 = ((e[:, 17:21] - e[:, 16:17]) & 0xFFFFFFFF).float()
        print("RES   processor 0, sums of squares: " + ", ".join(f"{n} {float(x0[:, i].mean()):.0f}/{float(x0[:, i].max()):.0f}"
              for i, n in enumerate(["own partial ready", "sends queued", "all tags", "x in its slot"])), flush=True)
        k = ((e[:, 12:15] - e[:, :1]) & 0xFFFFFFFF).float()
        print("RES   compute kernel, last statement of the " + ", ".join(
            f"{n} thread {float(k[:, i].mean()):.0f}/{float(k[:, i].max()):.0f}" for i, n in enumerate(["unpack", "math", "pack"])), flush=True)
        # the compute kernel's and processor 0's start stamps are both absolute: their difference per core
        ds = ((e[:, :1] - f[:, :1]) & 0xFFFFFFFF).float()
        ds = torch.where(ds > 2 ** 31, ds - 2 ** 32, ds)
        print(f"RES   compute kernel's start after processor 0's: {float(ds.mean()):.0f}/{float(ds.max()):.0f}", flush=True)
        g = f[:, 13:15].float()
        print(f"RES   processor 0, between two calls (back-to-back calls only): start to start {float(g[:, 0].mean()):.0f}/{float(g[:, 0].max()):.0f}"
              f" ticks, last statement to the next start {float(g[:, 1].mean()):.0f}/{float(g[:, 1].min()):.0f}/{float(g[:, 1].max()):.0f} (mean/min/max)", flush=True)
        marks = torch.cat([f[:, 11:13], f[:, 30:31], e[:, 24:25]], 1)
        if (marks >> 16 == 0xDEAD).any():
            print("RES   TIMEOUT marks:", [(i, [hex(int(v)) for v in marks[i] if int(v) >> 16 == 0xDEAD]) for i in range(f.shape[0]) if (marks[i] >> 16 == 0xDEAD).any()][:12], flush=True)
    if dbg:
        show("of the first fused call")
    if NXT is not None:
        check_tail()
    h1_3, y_3 = bits(two)
    print(f"RES two programs again, after the fused one: same bits as before {bool(torch.equal(h1_3, h1_2) and torch.equal(y_3, y_2))}", flush=True)

    if "notime" not in args:
        print(f"RES time: add + norm, then fc1 {trace_us(two):.1f} us, fused {trace_us(one):.1f} us", flush=True)
        print(f"RES   again:                    {trace_us(two):.1f} us, fused {trace_us(one):.1f} us", flush=True)
        if dbg:
            show("of the last call of the timing trace")
            # which stamp moves from call to call: max over cores, over the last calls of 40 traces of 12 calls
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(12):
                one()
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            rows, slow_rows = [], []
            for _ in range(40):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                e, f = A.ticks(), K.ticks()
                c = lambda i: float((((e[:, i] - e[:, 0]) & 0xFFFFFFFF).float() / 1350.0).max())
                d = lambda i: float((((f[:, i] - f[:, 0]) & 0xFFFFFFFF).float() / 1350.0).max())
                rows.append([c(7), d(2), d(4), c(8), d(5), d(6), d(7), c(11), c(14)])
                # the core that ends last (pack thread or processor 0), all its stamps after processor 0's start
                ce = lambda i: (((e[:, i] - f[:, 0]) & 0xFFFFFFFF).float() / 1350.0)
                df = lambda i: (((f[:, i] - f[:, 0]) & 0xFFFFFFFF).float() / 1350.0)
                j = int(torch.maximum(ce(14), df(8)).argmax())
                slow_rows.append([float(v[j]) for v in (ce(7), df(15), df(29), df(31), df(4), ce(8), ce(15), df(5), ce(9), df(6), ce(10),
                                                         df(7), ce(11), ce(12), ce(14), df(8))] + [j])
            ttnn.release_trace(dev, tid)
            sa = np.array(slow_rows)
            snames = ["x packed", "x slots 0..A here", "0..B here", "all x here", "group 0 usable (token)", "compute starts group 0",
                      "compute past the early wait", "group 1 usable", "compute starts group 1", "group 2 usable",
                      "compute starts group 2", "group 3 usable", "compute starts group 3", "unpack thread's end", "pack thread's end",
                      "processor 0's end"]
            print(f"RES fused, stamps of the core that ends last (us after its processor 0's start, median over 40 calls; A, B = "
                  f"{os.environ.get('EQ_DBG_A', '6')}, {os.environ.get('EQ_DBG_B', '8')}): "
                  + "; ".join(f"{nm} {v:.2f}" for nm, v in zip(snames, np.median(sa[:, :-1], 0)))
                  + f"; cores {sorted(set(int(v) for v in sa[:, -1]))[:8]}", flush=True)
            print("RES   the same, mean of the 10 fastest calls: " + "; ".join(
                f"{nm} {v:.2f}" for nm, v in zip(snames, sa[np.argsort(np.maximum(sa[:, 14], sa[:, 15]))][:10, :-1].mean(0))), flush=True)
            a = np.array(rows)
            names = ["x packed", "x queued", "group 0 usable", "group 0 started", "group 1 usable", "group 2 usable", "group 3 usable",
                     "group 3 started", "pack thread's end"]
            order = np.argsort(a[:, -1])
            fast, slow = a[order[:10]].mean(0), a[order[-10:]].mean(0)
            print("RES fused, stamps of the slowest core (us), mean of the fastest quarter of the calls -> of the slowest quarter: "
                  + "; ".join(f"{nm} {x:.1f} -> {y:.1f}" for nm, x, y in zip(names, fast, slow)), flush=True)
            print(f"RES   pack thread's end over 40 calls: min {a[:, -1].min():.1f} median {np.median(a[:, -1]):.1f} max {a[:, -1].max():.1f}", flush=True)
    stress = opt("stress", 0, int)
    if stress:
        ref = y_1
        outs = []
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for i in range(4):                                       # (two outputs kept: fc1's scratch needs 0.78 MB of a core)
            if PRE is not None:
                PRE.begin()
            if PRE is not None and "fetch" in args:
                ttnn.generic_op([PRE.t, wg], fetch_prog())
            h1, y = K.fused(H, O, wg, A, pre=PRE, nxt=NXT)
            ttnn.deallocate(h1)
            if i < 2:
                ttnn.deallocate(y)
            else:
                outs.append(y)
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        bad = 0
        for i in range(stress):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            for y in outs:
                bad += int(not torch.equal(ttnn.to_torch(y), ref))
        ttnn.release_trace(dev, tid)
        print(f"RES stress: {stress} x 4 back-to-back fused calls in a trace, outputs (2 per trace) that differ from the first: {bad}", flush=True)
        if NXT is not None:
            check_tail()
    K.end(); A.end()
except Exception as ex:
    import traceback
    print("ERR", type(ex).__name__, str(ex)[:1500], flush=True)
    print("ERR at:", [f"{f.name}:{f.lineno}" for f in traceback.extract_tb(ex.__traceback__)][-6:], flush=True)
ttnn.close_mesh_device(dev)
