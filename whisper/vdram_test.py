"""Vocabulary table entirely in DRAM (decoder option vocab=dram) vs the current SRAM / hot+cold table.

python3 /work/vdram_test.py <ja|en> <out.pt|-> [ref.pt ...] [key=value ...]
  decoder built as sram_whisper.py builds it (mm_fp32=1, fused=1 unless fused=0; keep list minus HF suppress tokens;
  English hot columns ranked by vocab/counts_en.npy); key=value are decoder options (vocab=dram, vgrid=11x8, vpcn=...).
  extra keys (not decoder options):
    sweep=GXxGY:pcn:bw[:sb],...   time the DRAM-table matmul (incl. the vector's sharded->interleaved) and the logits part
                                   for these program configs (real table, real decoder in L1)
    time=0                         skip the whole-token / logits-part timing
    hotorder=1                     (en) table columns in the split table's hot-first order (8-bit blocks share an
                                   exponent per 16 columns, so the column order changes the quantised weights)
    dummy=<bytes>                  an SRAM view of that many bytes per core on the 20 cores of rows 8-9, ending at the top
                                   of the arena (top part = the vocabulary ring's arena share, the rest below the arena
                                   base); filled with a pattern before the decoding and checked after it
    touch=1                        a view from the lowest free L1 address to the arena base on rows 8-9 filled with a
                                   pattern; after decoding + timing: the highest address the programs wrote on each core
Teacher-forced on the refs (layer_ref.py): argmax vs PyTorch fp32 over the same token set, logits PCC / max error;
logits saved (by token id) to <out.pt> for the comparison of two runs (vdram_cmp.py).
"""
import json, sys, time
import numpy as np
import torch
import ttnn
from transformers import GenerationConfig, WhisperForConditionalGeneration
import sram_decoder as S
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

REPO = "openai/whisper-large-v3-turbo"
lang, out_path = sys.argv[1], sys.argv[2]
refs = [a for a in sys.argv[3:] if "=" not in a]
opts = dict(mm_fp32=1, fused=1)
extra = {}
for a in sys.argv[3:]:
    if "=" in a:
        k, v = a.split("=", 1)
        (extra if k in ("sweep", "time", "dummy", "touch", "hotorder") else opts)[k] = int(v) if v.isdigit() else v
gen = GenerationConfig.from_pretrained(REPO)
sup = set(gen.suppress_tokens)
keep = [t for t in json.load(open(f"/work/vocab/keep_{lang}_100.json")) if t not in sup]
score = None
if lang == "en":
    score = np.load("/work/vocab/counts_en.npy").astype(np.float64)
    score[[gen.eos_token_id] + list(gen.begin_suppress_tokens)] = np.inf
if extra.get("hotorder"):      # vocab=dram with the columns in the hot-first order of the split table (same 8-bit blocks)
    cap = 18560
    top = set(sorted(range(len(keep)), key=lambda i: -float(score[keep[i]]))[:cap])
    keep = [t for i, t in enumerate(keep) if i in top] + [t for i, t in enumerate(keep) if i not in top]
sd = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).state_dict()
sd = {k: v for k, v in sd.items() if k.startswith(("model.decoder.", "proj_out."))}
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE,
                            trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG


def pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])


def trace_time(fn, iters=150):
    fn(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(iters + 20):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append(time.perf_counter() - t0)
    ttnn.release_trace(dev, tid)
    return float(np.median(ts[20:]))


def slope(fn, a=1, b=5):
    run = lambda n: (lambda: [fn() for _ in range(n)])
    return (trace_time(run(b)) - trace_time(run(a))) / (b - a)


def u8view(addr, size, ring):
    spec = ttnn.TensorSpec([ring.n * (size // 2048), 2048], ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT,
                           ring.mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (size // 2048, 2048)))
    spans = ttnn.PerNodeMeshDeviceMemorySpan({S.COORD: ttnn.PerNodeDeviceLocalMemorySpan(
        {c: ttnn.NodeLocalSpan(addr, size) for c in ring.core_list})})
    return ttnn.experimental_create_sram_tensor_view(dev, spec, spans)


def pattern(ring, size):
    g = torch.Generator().manual_seed(1234)
    return torch.randint(0, 256, (ring.n * (size // 2048), 2048), generator=g, dtype=torch.uint8)


try:
    dec = S.SramDecoder(dev, sd, keep, opts, hot_score=score)
    tab = dec.tab
    cols = torch.tensor(tab["cols"])
    real = ~tab["pad"]
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    print(f"INFO {lang}: {len(keep)} tokens -> {dec.n_table} columns ({dec.n_hot} in SRAM), opts {opts}, arena {dec.arena.size} B/core "
          f"at {dec.arena.base}, used per ring {[r.cursor for r in dec.rings]}, free L1 per core {mv.total_bytes_free_per_bank}, "
          f"final norm gamma/beta {dec.gamma.memory_config().buffer_type}, c_final on ring rows "
          f"{dec.layers[-1].r.core_list[0].y}-{dec.layers[-1].r.core_list[-1].y}", flush=True)
    voc = dec.voc
    top = dec.arena.base + dec.arena.size
    dummy = touch = None
    if "dummy" in extra:
        size = int(extra["dummy"]) // 2048 * 2048
        dummy = u8view(top - size, size, voc)
        dpat = pattern(voc, size)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(dpat, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT), dummy)
        print(f"INFO dummy view {size} B/core on rows 8-9, addresses [{top - size}, {top}) ({max(0, dec.arena.base - (top - size))} B "
              f"below the arena base {dec.arena.base})", flush=True)
    if extra.get("touch"):
        lo = dec.arena.base - mv.total_bytes_free_per_bank        # lowest address the allocator hands out
        tsize = (dec.arena.base - lo) // 2048 * 2048
        lo = dec.arena.base - tsize
        touch = u8view(lo, tsize, voc)
        tpat = pattern(voc, tsize)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(tpat, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT), touch)
        print(f"INFO touch view [{lo}, {dec.arena.base}) on rows 8-9 filled with a pattern", flush=True)

    pos = ttnn.from_torch(torch.zeros(S.H, dtype=torch.int32), dtype=ttnn.int32, device=dev)
    set_pos = lambda t: ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((S.H,), t, dtype=torch.int32), dtype=ttnn.int32), pos)

    # ---- exactness ---------------------------------------------------------------------------------------------------
    saved = dict(tokens=cols[real].clone(), logits={})
    tot = dict(steps=0, same_ref=0, dsteps=0, dsame=0)
    pccs, maxerr, margins = [], [], []
    for path in refs:
        ref = torch.load(path)
        dec.set_encoder(ref["enc"].float())
        xin = ref["in0"].float()
        rl = ref["logits"].float()
        T = xin.shape[0]
        lgs = []
        c_same = 0
        for t in range(T):
            s = dec.layers[0].new_stream(xin[t]); set_pos(t)
            s, logits = dec.step(s, pos)
            lg = ttnn.to_torch(logits).float().reshape(-1, dec.n_table)[0]
            ttnn.deallocate(s); ttnn.deallocate(logits)
            a, b = lg[real], rl[t][cols][real]
            lgs.append(a.clone())
            pccs.append(pcc(a, b)); maxerr.append(float((a - b).abs().max()))
            same = int(a.argmax()) == int(b.argmax())
            tot["steps"] += 1; tot["same_ref"] += same; c_same += same
            if t >= 3:
                tot["dsteps"] += 1; tot["dsame"] += same
            top2 = b.topk(2).values
            margins.append(float(top2[0] - top2[1]))
        saved["logits"][path.split("/")[-1]] = torch.stack(lgs)
        print(f"RES   {path.split('/')[-1]}: {T} positions, argmax = PyTorch {c_same}/{T}, pcc min {min(pccs[-T:]):.5f} mean "
              f"{np.mean(pccs[-T:]):.5f}, max abs error {max(maxerr[-T:]):.3f}", flush=True)
    if refs:
        print(f"RES exactness {lang} {opts}: {tot['steps']} teacher-forced positions, argmax = PyTorch fp32 (same token set) "
              f"{tot['same_ref']}/{tot['steps']} (decoding positions t >= 3: {tot['dsame']}/{tot['dsteps']}); logits pcc min "
              f"{min(pccs):.5f} mean {np.mean(pccs):.5f}, max abs error {max(maxerr):.3f} (PyTorch top-1 margin min "
              f"{min(margins):.3f}); {dec.ops} device ops/token", flush=True)
        if out_path != "-":
            torch.save(saved, out_path)

    # ---- time ----------------------------------------------------------------------------------------------------------
    last = dec.layers[-1].r
    xr = torch.randn(S.DM)
    x0 = torch.zeros(1, 1, 32, S.DM); x0[0, 0, 0] = xr
    yring = last if dec.vdram else voc                     # where the final vector lives before the vocabulary part
    yv = ttnn.from_torch(x0[:, :, :1, :], dtype=S.BF16, layout=S.TILE, device=dev, memory_config=yring.ws(S.D))

    def tail(lgt, n):
        lg = ttnn.sharded_to_interleaved(lgt, L1) if lgt.memory_config().is_sharded() else lgt
        if lg is not lgt:
            ttnn.deallocate(lgt)
        rm = ttnn.to_layout(ttnn.reshape(lg, (1, 1, n)), ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        ttnn.deallocate(lg)
        i = ttnn.argmax(rm, dim=-1)
        ttnn.deallocate(rm)
        return i

    if extra.get("sweep"):
        nc = dec.n_table
        W = dec.cold if dec.vdram else None
        if W is None:
            e = dec.proj.float()[cols].T.contiguous()
            W = ttnn.from_torch(e.reshape(1, 1, S.DM, nc), dtype=S.BFP8, layout=S.TILE, device=dev, memory_config=DRAM)
        wref = dec.proj.float()[cols].T
        ref = xr @ wref
        for c in str(extra["sweep"]).split(","):
            p = c.split(":")
            o = dict(vgrid=p[0], vpcn=int(p[1]), vbw=int(p[2]))
            if len(p) > 3:
                o["vsb"] = int(p[3])
            saved_o = dict(dec.opts); dec.opts.update(o)
            try:
                pc = dec.dram_pc(nc)
            except AssertionError as e:
                print(f"ERR sweep {c}: {e}", flush=True); dec.opts = saved_o; continue
            dec.opts = saved_o

            def mm(pc=pc):
                x = ttnn.sharded_to_interleaved(yv, L1)
                o = ttnn.matmul(x, W, program_config=pc, memory_config=L1, compute_kernel_config=dec.mm_k, dtype=S.BF16)
                ttnn.deallocate(x)
                return o
            try:
                o = mm(); r = ttnn.to_torch(o).float().reshape(-1, nc)[0]; ttnn.deallocate(o)
                t_mm = slope(lambda: ttnn.deallocate(mm()), 2, 10)
                t_lp = slope(lambda: ttnn.deallocate(tail(mm(), nc)), 2, 10)
                print(f"RES sweep {lang} {nc} cols {c:14s} (sb {pc.out_subblock_w}): matmul incl. vector to interleaved {t_mm*1e6:6.1f} us, "
                      f"logits part {t_lp*1e6:6.1f} us, pcc {pcc(r, ref):.5f}", flush=True)
            except Exception as e:  # noqa
                lines = [l.strip() for l in str(e).splitlines() if l.strip()]
                msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "clash" in l), lines[0] if lines else repr(e))
                print(f"ERR sweep {c}: {msg[:300]} | {' '.join(lines[1:3])[:300]}", flush=True)

    if extra.get("time", 1):
        xlast = torch.load(refs[-1])["in0"].float()[-1] if refs else torch.randn(S.DM) * 0.1
        s1 = dec.layers[0].new_stream(xlast)
        stream0 = ttnn.sharded_to_interleaved(s1, DRAM)
        ttnn.deallocate(s1)

        def token():
            s = ttnn.interleaved_to_sharded(stream0, dec.rings[0].ws(S.D))
            s, lgt = dec.step(s, pos)
            ttnn.deallocate(s)
            ttnn.deallocate(tail(lgt, dec.n_table))

        res = []
        for p in (30, 200):
            set_pos(p)
            res.append(slope(token, 1, 3))
        lp = slope(lambda: ttnn.deallocate(tail(dec.vocab(yv), dec.n_table)), 2, 10)
        print(f"RES time {lang} {opts}: whole token (decoder step + logits to DRAM row major + argmax) position 30 "
              f"{res[0]*1e6:.1f} us, position 200 {res[1]*1e6:.1f} us; logits part alone (vocabulary matmul(s) [+concat] + row "
              f"major + argmax) {lp*1e6:.1f} us", flush=True)

    if dummy is not None:
        back = ttnn.to_torch(dummy)
        bad = (back != dpat).reshape(voc.n, -1)
        print(f"RES dummy {dpat.numel() // voc.n} B/core: intact after decoding + timing on {int((~bad.any(1)).sum())}/{voc.n} cores, "
              f"{int(bad.sum())} bytes changed", flush=True)
    if touch is not None:
        back = ttnn.to_torch(touch).reshape(voc.n, -1)
        bad = back != tpat.reshape(voc.n, -1)
        hi = []
        for i, c in enumerate(voc.core_list):
            idx = torch.nonzero(bad[i]).flatten()
            hi.append(lo + int(idx.max()) + 1 if len(idx) else None)
        written = [h for h in hi if h is not None]
        lows = [lo + int(torch.nonzero(bad[i]).flatten().min()) if bool(bad[i].any()) else None for i in range(voc.n)]
        nb = bad.sum(1)
        hiw = [lo + int(torch.nonzero(bad[i, :tsize - 16384]).flatten().max()) + 1 if bool(bad[i, :tsize - 16384].any()) else None
               for i in range(voc.n)]
        print(f"RES touch: written bytes per core below the arena base on rows 8-9: min {int(nb.min())} max {int(nb.max())}; lowest "
              f"written address min {min([l for l in lows if l is not None], default=None)}; highest written address below "
              f"{dec.arena.base - 16384} (i.e. outside the top 16 KB): max {max([h for h in hiw if h is not None], default=None)}", flush=True)
        print(f"RES touch: below the arena base {dec.arena.base}, highest written address per core (rows 8-9): "
              f"{[(c.x, c.y, h) for c, h in zip(voc.core_list, hi)]}; cores written {len(written)}/{voc.n}; "
              f"max {max(written) if written else None} -> untouched below the base: "
              f"{dec.arena.base - max(written) if written else dec.arena.base - lo} B", flush=True)
except Exception as e:  # noqa
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "Out of Memory" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+5])[:900]}", flush=True)
    import traceback
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-5:], flush=True)
ttnn.close_mesh_device(dev)
