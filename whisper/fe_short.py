"""Shortened conv front end (EncPipe, FE_SHORT=1).

FastLogMel's features are one constant column from frame n - 8 on (n = audio frames + 8 zero frames, rounded up to
64). The two convolutions (k=3, stride 1 / 2, zero padding 1) contain nothing global, so on the first m >= n frames
they give the same values as on all 3000 for every output position that does not see the end of the input, and the
full output is constant from there to position 1498. tt-metal's conv1d gives the same BITS for those positions at
every length tried (fe_probe.py: 6 clips, 4-20 s, m from n to 2176 - only the short run's last row differs, and that
row equals the full run's position 1499, which sees the same constant input and the zero padding on its right).

So: the front end on m = bucket >= n frames (output S, R = m / 2 rows), then one program of ours (kernels/fe_fill.cpp)
writes the encoder's 1500-position input F: S rows 0..R-2, row R-2 repeated to 1498, S row R-1 at 1499, zero
tile padding rows 1500..1503.
Cost: the program adds ~0.02 ms (both NoCs, 80 cores); the full-length fallback adds a copy (~0.025 ms).
Every length keeps its own conv weights (DRAM) and sliding-window tables (L1_SMALL: sram_whisper opens the device with
8192 B when FE_SHORT=1).
"""
import os
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
TF, WT = 47, 40                    # tile rows / tile columns of F [1, 1500, 1280]


def _dm(p):
    return ttnn.DataMovementConfigDescriptor(
        processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[p],
        noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[p], noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)


def buckets_from_env():
    """FE_BUCKETS: comma-separated input lengths (multiples of 64, < 3000)"""
    bs = sorted({int(x) for x in os.environ.get("FE_BUCKETS", "768,1024,1280,1536,1792,2048,2304,2560").split(",") if x.strip()})
    assert all(b % 64 == 0 and 64 <= b <= 2944 for b in bs), bs
    return bs


def pick(buckets, n):
    """smallest bucket >= n (n = FastLogMel.frames_needed; None = no constant tail), else None (full length)"""
    if n is None:
        return None
    return next((b for b in buckets if b >= n), None)


def fill_program(dev, S, F, chunks=None):
    """ProgramDescriptor: S [1, R, 1280] -> F [1, 1500, 1280] (both bf16 tile DRAM interleaved)."""
    R = S.shape[-2]
    assert R % 32 == 0 and S.shape[-1] == 1280 and F.shape[-2] == 1500 and F.shape[-1] == 1280
    assert S.dtype == F.dtype == ttnn.bfloat16 and S.layout == F.layout == ttnn.TILE_LAYOUT
    TS = R // 32
    assert 2 <= TS <= TF - 1
    g = dev.compute_with_storage_grid_size()
    chunks = chunks or int(os.environ.get("FE_FILL_CHUNKS", "0")) or (g.x * g.y) // WT
    assert WT * chunks <= g.x * g.y
    cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(WT * chunks)]
    bounds = [round(TF * k / chunks) for k in range(chunks + 1)]
    rt, maxcopy = [], 0
    for i, c in enumerate(cores):
        tc, k = i % WT, i // WT
        tr0, tr1 = bounds[k], bounds[k + 1]
        maxcopy = max(maxcopy, max(0, min(tr1, TS - 1) - tr0))
        rt.append((c, [tc, tr0, tr1, S.buffer_address(), F.buffer_address()]))
    cs = ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in cores})
    ct = list(ttnn.TensorAccessorArgs(S).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(F).get_compile_time_args())
    npr = int(os.environ.get("FE_FILL_NP", "2"))
    slots = 3 + -(-maxcopy // npr)
    kd = [ttnn.KernelDescriptor(kernel_source=os.path.join(HERE, "kernels", "fe_fill.cpp"), core_ranges=cs, compile_time_args=ct,
                                named_compile_time_args=[("cb_buf", 0), ("wt", WT), ("ts", TS), ("tf", TF), ("last", 1499 - 32 * (TF - 1)),
                                                         ("who", who), ("np", npr), ("slots", slots)],
                                runtime_args=rt, config=_dm(who)) for who in range(npr)]
    size = npr * slots * 2048
    cb = ttnn.CBDescriptor(total_size=size, core_ranges=cs,
                           format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)])
    return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[cb])


def fill(dev, S, F, cache):
    """run the fill program (cached per (S address, F address))"""
    key = (S.buffer_address(), F.buffer_address(), tuple(S.shape))
    if key not in cache:
        cache[key] = fill_program(dev, S, F)
    ttnn.generic_op([S, F], cache[key])
    return F
