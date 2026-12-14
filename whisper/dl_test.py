"""Decoder with one program per layer (decoder option merged=1): agreement with PyTorch and time per token.

  cd /tt && python3 /work/dl_test.py <ref.pt> <keep.json> [key=value ...] [upto=k [npos=n]]
The input of layer 0 comes from a token table whose row t is PyTorch's layer-0 input at position t (position table
all zeros), so the first-layer embedding stage is part of the test. upto=k: debug run, the stream after each of the
first k layers against PyTorch's hidden states. lnp=0: layer-norm statistics on every core (before 2026-12-12),
lnp=1: partial sums with HiFi4 products; dl_debug=1: norm statistics and ticks per stage.
"""
import json, os, sys, time
import numpy as np
import torch
import ttnn
from transformers import WhisperForConditionalGeneration

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S
import fused as FU
import sram_fused as SF

ref = torch.load(sys.argv[1])
keep = json.load(open(sys.argv[2]))
opts = dict(mm_fp32=1, fused=1, vocab="dram", xattn=1, xattn_rows=4, lnf=1, sattn=1, merged=1, lnp="hifi2")
for a in sys.argv[3:]:
    k, v = a.split("=")
    opts[k] = int(v) if v.isdigit() else v
upto = opts.pop("upto", None)
n_layers = int(opts.pop("nl", 4))         # nl=k: a decoder of the first k layers only (unpaired / no DL_LNS checks; the accuracy lines then compare with 4 layers)
opts_dbg = {k: opts.pop(k) for k in ("npos", "dump", "arr") if k in opts}
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.float32).eval()
sd = model.state_dict()
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=0, trace_region_size=64 << 20)


def pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])


def rel(a, b):
    return float((a - b).norm() / b.norm())


try:
    dec = S.SramDecoder(dev, sd, keep, opts, n_layers=n_layers)
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    print(f"INFO arena {dec.arena.size} B/core, used per ring {[r.cursor for r in dec.rings]}, free L1 per core "
          f"{mv.total_bytes_free_per_bank}, table {len(keep)} tokens -> {dec.n_table} columns; scratch address % 64 = "
          f"{[l.sc.buffer_address() % 64 for l in dec.layers]}; DL_BIAS5 {dec.bias5}", flush=True)
    dec.set_encoder(ref["enc"].float())
    xin, xout, ids = ref["in0"].float(), ref["out3"].float(), ref["ids"]
    ref_logits = ref["logits"].float()[:, keep]
    T = xin.shape[0]
    RM = ttnn.ROW_MAJOR_LAYOUT
    dram = lambda host, dt: ttnn.from_torch(host, dtype=dt, layout=RM).to(dev, ttnn.DRAM_MEMORY_CONFIG)
    pos = dram(torch.zeros(S.H, dtype=torch.int32), ttnn.int32)
    tok = dram(torch.zeros(1, 1, dtype=torch.int32), ttnn.uint32)
    first = dict(tok=tok, embed=dram(xin, ttnn.bfloat16), pembed=dram(torch.zeros(448, S.DM), ttnn.bfloat16))

    def set_tp(t, p):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((S.H,), p, dtype=torch.int32), dtype=ttnn.int32, layout=RM), pos)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1, 1), t, dtype=torch.int32), dtype=ttnn.uint32, layout=RM), tok)

    if upto is not None:
        # debug: the stream after each of the first `upto` layers against PyTorch (teacher forced), first positions
        with torch.no_grad():
            hs = model.model.decoder(input_ids=torch.tensor([list(ids[:T])]), encoder_hidden_states=ref["enc"].float()[None],
                                     output_hidden_states=True).hidden_states
        print(f"INFO PyTorch layer-0 input vs the reference file: rel.err {rel(hs[0][0], xin):.2e}", flush=True)
        n = len(dec.layers)

        def host_layer(li, t):
            """Float32 intermediates of layer li at position t from the folded weights (teacher forced)."""
            f, H, D = dec.layers[li].f, S.H, S.D
            lnr = lambda x: (x.var(unbiased=False) + 1e-5).rsqrt()
            kv = []
            for p_ in range(t + 1):
                x = hs[li][0, p_]
                qkv = (lnr(x) * (x @ f["w_qkv"]) + f["b_qkv"]).reshape(H, 3, D)
                kv.append(qkv[:, 1:])
            q = qkv[:, 0]                                                   # 1/8 is in the q columns
            k, v = torch.stack([e[:, 0] for e in kv], 1), torch.stack([e[:, 1] for e in kv], 1)     # H, t+1, D
            a1 = (torch.softmax(torch.einsum("hd,htd->ht", q, k), -1)[:, :, None] * v).sum(1).reshape(-1)
            s1 = x + a1 @ f["w_o"] + f["c"][1]
            q2 = (lnr(s1) * (s1 @ f["w_cq"]) + f["b_cq"]).reshape(H, D)
            enc = ref["enc"].float()
            ck = (enc @ f["w_ck"]).reshape(-1, H, D).permute(1, 0, 2)
            cv = (enc @ f["w_cv"] + f["b_cv"]).reshape(-1, H, D).permute(1, 0, 2)
            a2 = (torch.softmax(torch.einsum("hd,htd->ht", q2, ck) * D ** -0.5, -1)[:, :, None] * cv).sum(1).reshape(-1)
            s2 = s1 + a2 @ f["w_co"] + f["c"][2]
            h = torch.nn.functional.gelu(lnr(s2) * (s2 @ f["w_fc1"]) + f["b_fc1"])
            s3 = s2 + h @ f["w_fc2"] + sd[f"model.decoder.layers.{li}.fc2.bias"].float()
            idx = torch.arange(S.FF).reshape(H, 2, S.FF // H // 2)
            return dict(qkv=qkv.reshape(-1), a1=a1, s1=s1, q2=q2.reshape(-1), a2=a2, s2=s2, h=h,
                        gh=torch.cat([h[idx[:, 0].reshape(-1)], h[idx[:, 1].reshape(-1)]]), s3=s3)
        for t in range(min(T, int(opts_dbg.get("npos", 3)))):
            set_tp(t, t)
            for k in range(1, upto + 1):
                lg = dec.step_merged(pos, first, upto=k)
                if lg is not None:
                    ttnn.deallocate(lg)
                ttnn.synchronize_device(dev)
                L = dec.layers[k - 1]
                nx = dec.layers[k] if k < n else L
                want = hs[k][0, t] if k < n else xout[t]
                # (the last layer: every core's own values - DL_BTAG leaves the final norm's stream out of gs; the same
                # bytes as gs held before)
                oth = SF.dense(nx.sc, FU.DL["gs"], S.DM) if k < n else SF.dense(L.sc, FU.DL["os"], 64).reshape(1, -1).expand(S.H, -1)
                got = oth[0]
                print(f"RES pos {t} after layer {k - 1}: stream vs PyTorch rel.err {rel(got, want):.5f} pcc {pcc(got, want):.6f}, "
                      f"error / |layer's change| {float((got - want).norm() / (want - hs[k - 1][0, t]).norm()):.4f}; "
                      f"same in all 20 gather buffers: {bool((oth == oth[0]).all())}; |x| {float(want.norm()):.2f} got {float(got.norm()):.2f}; "
                      f"attention out {float(L.area('ga', S.DM).norm()):.3f}, hidden {float(L.area('gh', S.FF).norm()):.3f}", flush=True)
                hl = host_layer(k - 1, t)
                ga, gs, gh = L.area("ga", S.DM), (L.area("gs", S.DM) if k < n else None), L.area("gh", S.FF)
                e = lambda a, b: f"rel.err {rel(a, b):.4f} (|ref| {float(b.norm()):.3f})"
                print(f"RES     host float32 check: layer output {e(want, hl['s3'])} [PyTorch vs host algebra]; cross-attention output {e(ga, hl['a2'])}; "
                      + (f"stream before the feed forward {e(gs, hl['s2'])}; " if gs is not None else "")
                      + f"hidden {e(gh, hl['gh'])}; hidden halves {rel(gh[:2560], hl['gh'][:2560]):.4f} / {rel(gh[2560:], hl['gh'][2560:]):.4f}; "
                      f"output vs host {e(got, hl['s3'])}; output - s2: device {float((got - hl['s2']).norm()):.3f} host {float((hl['s3'] - hl['s2']).norm()):.3f}", flush=True)
                if opts.get("dl_debug"):
                    import numpy as np_
                    w = ttnn.to_torch(L.sc).to(torch.int32).reshape(S.H, -1).numpy().astype("<i4")[:, FU.DL["dbg"] // 4:FU.DL["dbg"] // 4 + 8]
                    st = w.view(np_.float32).reshape(S.H, 4, 2)
                    xs = [hs[k - 1][0, t], hl["s1"], hl["s2"], hl["s3"]]
                    print(f"RES     norm statistics (r, mean) core 0: {[(round(float(a), 4), round(float(b), 5)) for a, b in st[0]]}; "
                          f"host {[(round(float((x.var(unbiased=False) + 1e-5).rsqrt()), 4), round(float(x.mean()), 5)) for x in xs]}; "
                          f"same on all cores {bool((w == w[0]).all())}", flush=True)
                # what the attention cores last received: [q2 | (k, first 8 values overwritten) | v] of every head
                ib = SF.dense(L.xc["asc"], FU.DA["ib"], 192)
                hq = hl["qkv"].reshape(S.H, 3, S.D)
                own = SF.dense(L.sc, FU.DL["os"], 64).reshape(-1)          # every core's own 64 stream values (= s3)
                oxh = SF.dense(L.sc, FU.DL["ox"], 256).reshape(-1)         # every core's own hidden values
                print(f"RES     attention inbox: cross query {e(ib[:, :64].reshape(-1), hl['q2'])}; self keys {e(ib[:, 72:128], hq[:, 1, 8:])}; "
                      f"self values {e(ib[:, 128:192], hq[:, 2])}; per-core own stream vs host output {e(own, hl['s3'])}; own hidden {e(oxh, hl['h'])}; "
                      f"first values q2 dev {[round(float(v), 3) for v in ib[0, :4]]} host {[round(float(v), 3) for v in hl['q2'][:4]]}; "
                      f"v dev {[round(float(v), 3) for v in ib[0, 128:132]]} host {[round(float(v), 3) for v in hq[0, 2, :4]]}; "
                      f"v core 5 dev {[round(float(v), 3) for v in ib[5, 128:132]]} host {[round(float(v), 3) for v in hq[5, 2, :4]]}", flush=True)
        raise SystemExit

    rows, same_ref, same_next, margins, yerr = [], 0, 0, [], []
    dump = [] if "dump" in opts_dbg else None
    for t in range(T):
        set_tp(t, t)
        # vp=1: the vocabulary program's float32 logits (its DRAM tensor: not freed)
        logits = dec.step_merged(pos, first, logits="dump" if dec.vp is not None else True)
        lg = ttnn.to_torch(logits).float().reshape(-1, dec.n_table if dec.vp is None else logits.shape[-1])[0][:len(keep)]   # (vp: the table may be padded further)
        if dump is not None:
            # raw bytes (as int32 words) of what fc2 reads (gh) on every core of every layer, of the stream each layer
            # left in the next ring's gather buffer (the last: its own, after the final norm's round), and of the logits
            wd = lambda sc, off, nb: ttnn.to_torch(sc).to(torch.int32).reshape(S.H, -1)[:, off // 4:(off + nb) // 4].clone()
            nl = len(dec.layers)
            # (the last two: the final stream, every core's own 64 values side by side - what the last ring's gs held
            # after the final norm's round before DL_BTAG, read for both entries; same bytes)
            fin_gs = lambda: wd(dec.layers[-1].sc, FU.DL["os"], 128).reshape(1, -1).expand(S.H, -1).clone()
            dump.append(dict(gh=[wd(l.sc, FU.DL["gh"], 10240) for l in dec.layers],
                             gs=[wd(dec.layers[i + 1].sc, FU.DL["gs"], 2560) if i + 2 < nl else fin_gs() for i in range(nl)],
                             y=ttnn.to_torch(dec.fin["y"]).clone(), lg=ttnn.to_torch(logits).clone(),
                             # self-attention caches (rows 0..t) of every layer, at the last position
                             kv=[(ttnn.to_torch(l.kcr).clone(), ttnn.to_torch(l.vcr).clone()) for l in dec.layers] if t == T - 1 else None))
        if dec.vp is None:
            ttnn.deallocate(logits)
        got = SF.dense(dec.layers[-1].sc, FU.DL["os"], 64).reshape(-1)    # the final stream (every core's own values)
        with torch.no_grad():
            y_ref = model.model.decoder.layer_norm(xout[t])
        y_dev = ttnn.to_torch(dec.fin["y"]).float().reshape(-1, S.DM)[0]
        yerr.append(rel(y_dev, y_ref))
        tk, rtok = keep[int(lg.argmax())], keep[int(ref_logits[t].argmax())]
        same_ref += tk == rtok
        if t + 1 < T:
            same_next += tk == ids[t + 1]
        top2 = ref_logits[t].topk(2).values
        margins.append(float(top2[0] - top2[1]))
        rows.append((pcc(got, xout[t]), float((got - xout[t]).norm() / (xout[t] - xin[t]).norm()), pcc(lg, ref_logits[t]),
                     float((lg - ref_logits[t]).abs().max())))
    if dump is not None:
        torch.save(dump, opts_dbg["dump"])
        print(f"INFO dumped {len(dump)} positions to {opts_dbg['dump']}", flush=True)
    r = np.array(rows)
    print(f"RES merged decoder, {T} positions, {dec.ops} device ops/token, opts {sys.argv[3:]}:")
    print(f"RES   next token = PyTorch argmax (same vocabulary): {same_ref}/{T}; = greedy transcript token: {same_next}/{T-1}")
    print(f"RES   final hidden state: pcc min {r[:,0].min():.5f} mean {r[:,0].mean():.5f}; error / |change over 4 layers| mean {r[:,1].mean():.4f} max {r[:,1].max():.4f}")
    print(f"RES   final norm output vs PyTorch: rel.err mean {np.mean(yerr):.4f} max {np.max(yerr):.4f}")
    print(f"RES   logits: pcc min {r[:,2].min():.5f} mean {r[:,2].mean():.5f}; max abs error {r[:,3].max():.3f} (PyTorch top-1 margin: min {min(margins):.2f}, median {np.median(margins):.2f})", flush=True)

    def trace_time(fn, n, iters=150):
        def run():
            for _ in range(n):
                fn()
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

    if opts.get("dl_debug"):
        # wall-clock ticks at the stage boundaries of each layer core (kernels/dl_io.cpp), after one token
        set_tp(T - 1, T - 1)
        ttnn.deallocate(dec.step_merged(pos, first)); ttnn.synchronize_device(dev)
        if opts_dbg.get("arr"):
            # raw debug words of every layer (ring: tmp + dbg area, helpers: hdbg, attention cores: dbg) for an
            # offline analysis of the gathers' arrival times (kernels/dl_io.cpp rec_wait, da_io.cpp words 80/81)
            rw_ = lambda t, off, n: (ttnn.to_torch(t).to(torch.int64).reshape(S.H, -1)[:, off // 4:off // 4 + n] & 0xFFFFFFFF).clone()
            torch.save([dict(tmp=rw_(l.sc, FU.DL["tmp"], 32), dbg=rw_(l.sc, FU.DL["dbg"], 128),
                             hdbg=rw_(l.partner.sc, FU.DL["hdbg"], 80) if getattr(l, "partner", None) is not None else None,
                             adbg=rw_(l.xc["asc"], FU.DA["dbg"], 96)) for l in dec.layers], opts_dbg["arr"])
            print(f"INFO arrival words saved to {opts_dbg['arr']}", flush=True)
        names = ["embed", "gather", "ln+qkv", "self attn", "out+send", "gather", "ln+cq", "cross attn", "out+send", "gather",
                 "ln+fc1+gelu+send", "gather h", "fc2", "to next/final"]
        for li, l in enumerate(dec.layers):
            w = ttnn.to_torch(l.sc).to(torch.int64).reshape(S.H, -1)[:, FU.DL["dbg"] // 4 + 16:FU.DL["dbg"] // 4 + 16 + 15] & 0xFFFFFFFF
            d = ((w[:, 1:] - w[:, :-1]) & 0xFFFFFFFF).float()
            tot = float(d.sum(1).mean())
            print(f"RES layer {li} ticks per stage (mean over 20 cores; total {tot:.0f}; min/max core total {float(d.sum(1).min()):.0f}/{float(d.sum(1).max()):.0f}): "
                  + ", ".join(f"{n} {float(v):.0f}" for n, v in zip(names, d.mean(0))), flush=True)
            if FU.W40:
                # the helpers of this layer's fc1 (the partner ring; fused.DL["hdbg"]): words 4.. data movement ticks,
                # 16.. pack, 24.. math, 32.. unpack thread. Ticks relative to the ring core with the same index (the
                # wall clocks of different cores are assumed to agree - check: "start" should be ~ the ring's start)
                hw = ttnn.to_torch(l.partner.sc).to(torch.int64).reshape(S.H, -1)[:, FU.DL["hdbg"] // 4:FU.DL["hdbg"] // 4 + 40] & 0xFFFFFFFF
                rel_ = lambda v: (((v - w[:, 0]) + (1 << 31)) & 0xFFFFFFFF).float() - float(1 << 31)
                hn = (["start", "qkv input here", "qkv done"] if FU.W40_QKV else ["start"]) + \
                     ["fc1 input here", "fc1+gelu done", "h issued", "delivered"]
                print(f"RES layer {li} helpers (ticks after the ring core's start, mean / min / max over 20): "
                      + ", ".join(f"{n} {float(rel_(hw[:, 4 + j]).mean()):.0f}/{float(rel_(hw[:, 4 + j]).min()):.0f}/{float(rel_(hw[:, 4 + j]).max()):.0f}"
                                  for j, n in enumerate(hn))
                      + "; ring (same reference): gathered (2) " + f"{float(rel_(w[:, 2]).mean()):.0f}"
                      + f", qkv sent (3) {float(rel_(w[:, 3]).mean()):.0f}, self attn back (4) {float(rel_(w[:, 4]).mean()):.0f}"
                      + f", stream sent (9) {float(rel_(w[:, 9]).mean()):.0f}"
                      + f", gathered (10) {float(rel_(w[:, 10]).mean()):.0f}, fc1 sent (11) {float(rel_(w[:, 11]).mean()):.0f}"
                      + f", h gathered (12) {float(rel_(w[:, 12]).mean()):.0f}", flush=True)
                rw = ttnn.to_torch(l.sc).to(torch.int64).reshape(S.H, -1)[:, FU.DL["dbg"] // 4:FU.DL["dbg"] // 4 + 8]
                same = [bool((hw[:, 0] == rw[:, 0]).all())] if FU.W40_QKV else []
                same.append(bool((hw[:, 2 if FU.W40_QKV else 0] == rw[:, 4]).all()))
                print(f"RES layer {li} helper r (q/k/v, fc1) same as the ring's: {same}", flush=True)
            if li == 1:
                # the compute kernel's own samples (each thread after its instructions have drained), us after the layer's start
                a = ttnn.to_torch(l.sc).to(torch.int64).reshape(S.H, -1)[:, FU.DL["dbg"] // 4:FU.DL["dbg"] // 4 + 128] & 0xFFFFFFFF
                t0 = a[:, 17:18]
                us = lambda blk: (((blk - t0) & 0xFFFFFFFF).float() / 1350.0).mean(0)
                ev = [(float(v), f"io: {n} done") for n, v in zip(names[1:], us(a[:, 18:31]))]
                st = ["qkv", "out", "cq", "co", "fc1", "fc2"]
                lns = bool(FU.LNS_K) and getattr(l, "stats", None) is not None
                un = [f"{n}: {e}" for n in st for e in ((("start",) if lns else ("start", "r read back")) if n in ("qkv", "cq", "fc1") else ("start",))]
                ma = [f"{n}: {e}" for n in st for e in ((("matmul done", "r here", "scaled, bias added") if lns else
                                                          ("statistics computed", "matmul done", "scaled, bias added")) if n in ("qkv", "cq", "fc1")
                                                         else ("matmul done", "residual, bias added", "partial sums computed"))]
                pk = [f"{n}: {e}" for n in st for e in ((("math done (GELU done)", "packed") if lns else
                                                          ("statistics packed", "math done (GELU done)", "packed")) if n in ("qkv", "cq", "fc1")
                                                         else ("packed", "partial sums packed"))]
                for nm, base, lab in (("unpack", 96, un), ("math", 64, ma), ("pack", 32, pk)):
                    ev += [(float(v), f"{nm} thread, {n}") for n, v in zip(lab, us(a[:, base:base + len(lab)]))]
                if lns and not FU.LNS_RING:
                    # the stats cores = attention cores j * 20 / K (fused.DA["sdbg"] + 24 L): per norm [slots here, r sent]
                    sw = ttnn.to_torch(l.xc["asc"]).to(torch.int64).reshape(S.H, -1)[:, FU.DA["sdbg"] // 4 + 6 * l.lidx:FU.DA["sdbg"] // 4 + 6 * l.lidx + 6] & 0xFFFFFFFF
                    tr = t0.reshape(-1).double().mean()
                    sus = lambda v: float((((v - int(tr)) + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)) / 1350.0
                    for j in range(FU.LNS_K):
                        row = sw[j * (S.H // FU.LNS_K)]
                        sl = [f"{n}: {e}" for n in ("qkv", "cq", "fc1") for e in ("slots here", "r sent")]
                        ev += [(sus(row[k]), f"stats (attention) core {j}, {n}") for k, n in enumerate(sl)]
                elif lns:
                    # the stats cores (fused.DL["sdbg"]; core j * 20 / K of ring l.stats): io 0..6, pack 8.., math 12.., unpack 16..
                    sw = ttnn.to_torch(l.stats.sc).to(torch.int64).reshape(S.H, -1)[:, FU.DL["sdbg"] // 4:FU.DL["sdbg"] // 4 + 20] & 0xFFFFFFFF
                    tr = t0.reshape(-1).double().mean()
                    for j in range(FU.LNS_K):
                        row = sw[j * (S.H // FU.LNS_K)]
                        sus = lambda v: float((((v - int(tr)) + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)) / 1350.0
                        sl = ["start"] + [f"{n}: {e}" for n in ("qkv", "cq", "fc1") for e in ("slots here", "r sent")]
                        ev += [(sus(row[k]), f"stats core {j}, io {n}") for k, n in enumerate(sl)]
                        for nm, base in (("pack", 8), ("math", 12), ("unpack", 16)):
                            ev += [(sus(row[base + k]), f"stats core {j}, {nm} {n}") for k, n in enumerate(("qkv", "cq", "fc1"))]
                print("RES layer 1 timeline (us after its start, mean of 20 cores):", flush=True)
                prev = 0.0
                for v, n in sorted(ev):
                    print(f"RES   {v:7.2f}  (+{v - prev:5.2f})  {n}", flush=True)
                    prev = v

                # the attention cores of the layer (their own clocks; us after message 1 arrived)
                b = ttnn.to_torch(l.xc["asc"]).to(torch.int64).reshape(S.H, -1)[:, FU.DA["dbg"] // 4:FU.DA["dbg"] // 4 + 96] & 0xFFFFFFFF
                t0 = b[:, 64:65]
                us = lambda blk: (((blk - t0) & 0xFFFFFFFF).float() / 1350.0).mean(0)
                nch = (FU.XA_KEYS // 128) // FU.XA4_CHUNK
                io = ["self: message here", "self: rows in place", "self: result copied", "self: writes issued",
                      "cross: message here", "cross: query in place", "cross: result copied", "cross: writes issued"]
                ma = ["self: scores", "self: exp", "self: p v, sum", "self: normalized"] + \
                     [f"cross: chunk {c} {e}" for c in range(nch) for e in ("scores", "exp")] + ["cross: p v", "cross: sum", "cross: normalized"]
                pk = ["self: p packed", "self: result packed"] + [f"cross: chunk {c} p packed" for c in range(nch)] + ["cross: result packed"]
                ev = []
                for nm, base, lab in (("io", 64, io), ("math thread", 0, ma), ("pack thread", 32, pk)):
                    ev += [(float(v), f"{nm}, {n}") for n, v in zip(lab, us(b[:, base:base + len(lab)]))]
                print("RES layer 1 attention cores (us after message 1, mean of 20 cores):", flush=True)
                prev = 0.0
                for v, n in sorted(ev):
                    print(f"RES   {v:7.2f}  (+{v - prev:5.2f})  {n}", flush=True)
                    prev = v

    if dec.vp is not None:
        # vp=1: the program writes its argmax (a table column) into the token the next step embeds, which indexes this
        # test's small token table out of range in a multi-step trace (hung the card once): no timing
        raise SystemExit
    full = lambda: ttnn.deallocate(dec.step_merged(pos, first))
    for p in (T - 1, 200):
        set_tp(T - 1, p)
        (t1, p1), (t3, _) = trace_time(full, 1), trace_time(full, 3)
        print(f"RES time per token, position {p:3d}: {(t3 - t1) / 2 * 1e6:7.1f} us (embedding + 4 layers + final norm + vocabulary matmul)  "
              f"[trace of 1 token: median {t1*1e6:.0f} us, p99 {p1*1e6:.0f} us; 3 tokens: {t3*1e6:.0f} us]", flush=True)
        for k in range(1, len(dec.layers)):
            part = lambda: dec.step_merged(pos, first, upto=k)
            (a1, _), (a3, _) = trace_time(part, 1), trace_time(part, 3)
            print(f"RES   first {k} layer(s): {(a3 - a1) / 2 * 1e6:7.1f} us", flush=True)
except SystemExit:
    pass
except Exception as e:  # noqa
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "Out of Memory" in l or "error:" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+8])[:1800]}", flush=True)
    import traceback
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-5:], flush=True)
ttnn.close_mesh_device(dev)
