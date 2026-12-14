"""Cold part of a split vocabulary table: stock matmul over an 8-bit table in DRAM on the final hidden vector, with
the decoder's SRAM arena allocated (so only ~190 KB of L1 per core is free for program buffers, as in the real run).

python3 /work/cold_probe.py [n_cold] [option ...]
Every option is checked against torch (PCC) and timed as a trace of `reps` identical ops (slope between rep counts).
"""
import sys, time
import numpy as np
import torch
import ttnn
import sram_decoder as S
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

N_COLD = int(sys.argv[1]) if len(sys.argv) > 1 else 15554
OPTS = sys.argv[2:] or ["auto", "1d110", "1d100", "1d50", "dram20", "dram20w2", "dram10", "chain"]
K = S.DM
BF16, BFP8 = ttnn.bfloat16, ttnn.bfloat8_b
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE,
                            trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
arena = S.Arena(dev, 1_267_712)
voc = S.Ring(dev, 10, 2, 0, 8, arena)
mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
dg = dev.dram_grid_size()
print(f"INFO free L1 per core {mv.total_bytes_free_per_bank} B, dram grid {dg.x}x{dg.y}, compute grid "
      f"{dev.compute_with_storage_grid_size().x}x{dev.compute_with_storage_grid_size().y}", flush=True)
mm_k = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                                              fp32_dest_acc_en=True, packer_l1_acc=True, dst_full_sync_en=True)
torch.manual_seed(0)
xr = torch.randn(K)
Wfull = torch.randn(K, 32 * 1280) * 0.05            # enough columns for any padding below


def pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])


# the final hidden vector as the decoder has it: width-sharded over the vocabulary ring, 64 per core
x0 = torch.zeros(1, 1, 32, K); x0[0, 0, 0] = xr
yv = ttnn.from_torch(x0[:, :, :1, :], dtype=BF16, layout=S.TILE, device=dev, memory_config=voc.ws(S.D))


def trace_time(step, reps, iters=100):
    def run():
        for _ in range(reps):
            o = step()
            for t in (o if isinstance(o, (list, tuple)) else [o]):
                ttnn.deallocate(t)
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


def bench(name, step, check, reps=(2, 10)):
    try:
        p = check(step())
        t = [trace_time(step, r) for r in reps]
        print(f"RES {name:58s} {(t[1]-t[0])/(reps[1]-reps[0])*1e6:7.1f} us/op  pcc={p:.5f}  "
              f"[{reps[0]}:{t[0]*1e6:.0f}us {reps[1]}:{t[1]*1e6:.0f}us]", flush=True)
    except Exception as e:  # noqa
        lines = [l.strip() for l in str(e).splitlines() if l.strip()]
        msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "Out of Memory" in l), lines[0] if lines else repr(e))
        i = lines.index(msg) if msg in lines else 0
        print(f"ERR {name}: {' | '.join(lines[i:i+3])[:500]}", flush=True)


def flat(o, n):
    return ttnn.to_torch(o).float().reshape(-1, o.shape[-1])[0, :n]


def chk(n, ref_w):
    ref = xr @ ref_w
    def f(o):
        r = flat(o, n); ttnn.deallocate(o)
        return pcc(r, ref[:n])
    return f


def interleaved_w(n):
    return ttnn.from_torch(Wfull[:, :n].reshape(1, 1, K, n).contiguous(), dtype=BFP8, layout=S.TILE, device=dev, memory_config=DRAM)


def s2i(t, mem=L1):
    return ttnn.sharded_to_interleaved(t, mem)


nt = -(-N_COLD // 32)
n32 = nt * 32
Wi = None
for opt in OPTS:
    if opt in ("auto", "auto_dram_out") or opt.startswith("1d"):
        if Wi is None:
            Wi = interleaved_w(n32)
        out_mem = DRAM if opt == "auto_dram_out" else L1
        if opt.startswith("auto"):
            step = lambda: ttnn.matmul(s2i(yv), Wi, compute_kernel_config=mm_k, memory_config=out_mem, dtype=BF16)
        else:
            bw = int(opt[2:].split("b")[1].split("s")[0]) if "b" in opt[2:] else 2
            sb = int(opt.split("s")[1]) if "s" in opt[2:] else None
            cores = int(opt[2:].split("b")[0].split("s")[0])
            pcn = -(-nt // cores)
            sb = sb or max(d for d in (1, 2, 4) if pcn % d == 0)
            gx, gy = (11, 10) if cores > 100 else (10, -(-cores // 10)) if cores >= 10 else (cores, 1)
            pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=bw, out_subblock_h=1,
                out_subblock_w=sb, per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None,
                mcast_in0=True)
            step = lambda pc=pc: ttnn.matmul(s2i(yv), Wi, program_config=pc, compute_kernel_config=mm_k, memory_config=L1, dtype=BF16)
            opt = f"{opt} (per_core_N {pcn}, in0_block_w {bw}, subblock {sb}, grid {gx}x{gy})"
        bench(f"[cold {N_COLD}] s2i + matmul {opt}", step, chk(N_COLD, Wfull[:, :n32]))
    elif opt.startswith("dram"):
        # DRAM-sharded program: weights width-sharded over the DRAM banks, in0 = the vector width-sharded on the vocabulary
        # ring (20 cores, or resharded to fewer), output width-sharded on the same cores
        spec = opt[4:]
        nw = int(spec.split("w")[1]) if "w" in spec else 1
        ncore = int(spec.split("w")[0])
        nb = dg.x * dg.y
        unit = 32 * np.lcm(nb * nw, ncore)
        npad = int(-(-N_COLD // unit) * unit)
        Wp = torch.zeros(K, npad); Wp[:, :N_COLD] = Wfull[:, :N_COLD]
        wmem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                 ttnn.ShardSpec(ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nb - 1, 0))}),
                                                [K, npad // nb], ttnn.ShardOrientation.ROW_MAJOR))
        try:
            Wd = ttnn.from_torch(Wp.reshape(1, 1, K, npad), dtype=BFP8, layout=S.TILE, device=dev, memory_config=wmem)
        except Exception as e:  # noqa
            print(f"ERR {opt} weight: {str(e).splitlines()[0][:200]}", flush=True); continue
        if ncore == 20:
            ring, xin = voc, (lambda: yv)
        else:
            ring = S.Ring(dev, ncore if ncore < 10 else 10, max(1, ncore // 10), 0, 8 if ncore <= 10 else 8)
            xin = lambda ring=ring: ttnn.reshard(yv, ring.ws(K // ring.n))
        pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=K // ring.n // 32, per_core_M=1, per_core_N=npad // ring.n // 32, fused_activation=None,
            num_workers_per_dram_bank=nw)
        step = lambda pc=pc, ring=ring, xin=xin: ttnn.matmul(xin(), Wd, program_config=pc, compute_kernel_config=mm_k,
                                                             memory_config=ring.ws(npad // ring.n), dtype=BF16)
        bench(f"[cold {N_COLD}->{npad}] DRAM-sharded, in0/out on {ring.n} cores, {nw} worker/bank", step, chk(N_COLD, Wp))
        ttnn.deallocate(Wd)

# ---- moving the hot logits (width-sharded on the vocabulary ring) to where concat / argmax can take them -------------
for opt in OPTS:
    if not opt.startswith("move"):
        continue
    n = int(opt[4:])
    lt = torch.zeros(1, 1, 32, n); lt[0, 0, 0] = torch.randn(n)
    lg = ttnn.from_torch(lt[:, :, :1, :], dtype=BF16, layout=S.TILE, device=dev, memory_config=voc.ws(n // voc.n))
    ref = lt[0, 0, 0]
    ok = lambda o: (lambda r: pcc(r, ref))(flat(o, n))
    bench(f"[{n} logits] sharded_to_interleaved -> L1", lambda: ttnn.sharded_to_interleaved(lg, L1), ok)
    bench(f"[{n} logits] sharded_to_interleaved -> DRAM", lambda: ttnn.sharded_to_interleaved(lg, DRAM), ok)
    bench(f"[{n} logits] to_memory_config L1 interleaved", lambda: ttnn.to_memory_config(lg, L1), ok)
    bench(f"[{n} logits] untilize (sharded)", lambda: ttnn.untilize(lg), ok)
    bench(f"[{n} logits] to_layout row major (sharded in -> L1 interleaved)",
          lambda: ttnn.to_layout(lg, ttnn.ROW_MAJOR_LAYOUT, memory_config=L1), ok)
    bench(f"[{n} logits] to_layout row major (sharded in -> DRAM)",
          lambda: ttnn.to_layout(lg, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM), ok)
    li = ttnn.sharded_to_interleaved(lg, L1)
    bench(f"[{n} logits] (interleaved L1) reshape + to_layout row major -> DRAM",
          lambda: ttnn.to_layout(ttnn.reshape(li, (1, 1, n)), ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM), ok)
    rm = ttnn.to_layout(ttnn.reshape(li, (1, 1, n)), ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
    bench(f"[{n} logits] argmax of row major DRAM", lambda: ttnn.argmax(rm, dim=-1),
          lambda o: float(int(ttnn.to_torch(o).reshape(-1)[0]) == int(ref.argmax())))
    half = n // 2 // 640 * 640
    if half:
        a = ttnn.from_torch(lt[:, :, :1, :half], dtype=BF16, layout=S.TILE, device=dev, memory_config=voc.ws(half // voc.n))
        b = ttnn.from_torch(lt[:, :, :1, half:], dtype=BF16, layout=S.TILE, device=dev, memory_config=voc.ws((n - half) // voc.n))
        bench(f"[{n} logits] concat of 2 width-sharded parts -> width-sharded (per-core order)",
              lambda: ttnn.concat([a, b], dim=3, memory_config=voc.ws(n // voc.n)),
              lambda o: pcc(flat(o, n), torch.cat([lt[0, 0, 0, :half].reshape(voc.n, -1), lt[0, 0, 0, half:].reshape(voc.n, -1)], 1).reshape(-1)))
    for t in (lg, li, rm):
        ttnn.deallocate(t)
