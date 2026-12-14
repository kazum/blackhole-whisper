"""Custom programs for the SRAM decoder, launched from Python with ttnn.generic_op.

gather_mm(): the ring all-gather matmul (tt-metal's gather_in0 1D matmul, in1 resident in L1) rebuilt as a
ProgramDescriptor. With kernels=STOCK it runs tt-metal's own three kernels unchanged (reference point for output and
time); with our compute kernel (kernels/gmm_compute.cpp) it can add resident row vectors to the result and write
into an existing tensor, so "matmul + bias", "matmul + bias + GELU" and "stream += matmul" are one launch each.
"""
import os
import torch
import ttnn

KDIR = "ttnn/cpp/ttnn/operations/matmul/device/kernels"
HERE = os.path.dirname(os.path.abspath(__file__))
STOCK = dict(in0=f"{KDIR}/dataflow/reader_bmm_tile_layout_in0_ring_all_gather.cpp",
             in1=f"{KDIR}/dataflow/reader_bmm_tile_layout_in1_ring_all_gather.cpp",
             compute=f"{KDIR}/compute/bmm_large_block_zm_fused_bias_activation_gathered.cpp")
OURS = dict(STOCK, compute=f"{HERE}/kernels/gmm_compute.cpp")
OURS_LN = dict(STOCK, compute=f"{HERE}/kernels/gmm_ln_compute.cpp")     # layer norm of x fused in (see gather_mm ln=)
CB_ONES, CB_R = 12, 13
TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.float32: 4096}
CB_IN0, CB_IN1, CB_IN2, CB_SYNC, CB_SYNC2, CB_OUT, CB_PART, CB_ONE, CB_X0 = range(9)
GELU = 1   # KernelActivation value in bmm_fused_activation.hpp (checked at import of the kernel, see gelu_params)


def _cb(index, dtype, page, total, cores):
    return ttnn.CBDescriptor(total_size=total, core_ranges=cores,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])


def gather_mm(dev, cores, core_list, x, w, out, *, fidelity=ttnn.MathFidelity.HiFi2, fp32=True, l1acc=True,
              full_sync=True, kernels=STOCK, activation=None, one=None, extras=(), partials=True, flags=(), ln=None):
    """ProgramDescriptor for out = x @ w (+ sum of `extras`) on a ring.

    x      [1,1,1,K] width-sharded over the ring (bfloat16), w [1,1,K,N] width-sharded in L1 on the same cores,
    out    preallocated [1,1,1,N] width-sharded on the ring.
    extras resident row-vector tensors shaped like out (only with our compute kernel): each is added to the result.
           `out` itself may be listed: then the program accumulates into it (out += x @ w).
    one    a 1-tile tensor per core with a 1.0 at [0,0] (needed when extras are given).
    ln     dict(eps=, ones=<1 tile of ones per core>) with kernels=OURS_LN: x is layer-normalised (no gain/bias) before
           the matmul. w must then have the mean over its rows removed from every column (see center_rows).
    """
    n = len(core_list)
    x_dt, w_dt, o_dt = x.dtype, w.dtype, out.dtype
    k_t = x.memory_config().shard_spec.shape[1] // 32          # in0 shard width in tiles = in0_block_w
    n_t = out.memory_config().shard_spec.shape[1] // 32         # output tiles per core
    n_total_t = out.shape[-1] // 32
    assert n_t <= 8, "one output sub-block only (no spill): at most 8 tiles per core"
    in0_tile, in1_tile, out_tile = TILE_BYTES[x_dt], TILE_BYTES[w_dt], TILE_BYTES[o_dt]
    part_dt = ttnn.float32 if fp32 else (ttnn.bfloat16 if l1acc else o_dt)
    cbs = [ttnn.cb_descriptor_from_sharded_tensor(CB_IN0, x),
           ttnn.cb_descriptor_from_sharded_tensor(CB_IN1, w),
           _cb(CB_IN2, x_dt, in0_tile, max((n - 1) * k_t, 1) * in0_tile, cores),
           _cb(CB_SYNC, ttnn.uint16, 16, 16, cores),
           _cb(CB_SYNC2, ttnn.uint16, 16, 16, cores),
           ttnn.cb_descriptor_from_sharded_tensor(CB_OUT, out)]
    if partials:        # tt-metal's kernel wants a partials buffer even when it never spills
        cbs.append(_cb(CB_PART, part_dt, TILE_BYTES[part_dt], n_t * TILE_BYTES[part_dt], cores))
    extra_ids = []
    if extras:
        assert one is not None and kernels is not STOCK
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_ONE, one))
        for j, e in enumerate(extras):
            cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_X0 + j, e))
            extra_ids.append(CB_X0 + j)

    if ln is not None:
        assert kernels is OURS_LN and one is not None
        import struct
        bits = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
        if not extras:
            cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_ONE, one))
        cbs += [ttnn.cb_descriptor_from_sharded_tensor(CB_ONES, ln["ones"]), _cb(CB_R, ttnn.float32, 4096, 4096, cores)]
        ln_named = [("cb_ones", CB_ONES), ("cb_r", CB_R), ("ln_inv_n", bits(1.0 / x.shape[-1])), ("ln_eps", bits(ln["eps"]))]

    in0_ct = [k_t, 1, 1, n, 0]
    row_bytes = n_t * in1_tile
    page = min(row_bytes, 8192)
    in1_ct = [0, 0, k_t, n_t, n_total_t, n, 1, page, row_bytes % 8192 if row_bytes > 8192 else row_bytes,
              -(-row_bytes // page), 0, 0] + list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    blk = n_t * k_t
    comp_ct = [k_t, 1, k_t, k_t, 1, blk, blk * in1_tile, blk * n * in1_tile, n_t, n, 1, n_t, n_t, 1, n_t, 0, 0, 0]
    named = [("cb_in0", CB_IN0), ("cb_in1", CB_IN1), ("cb_in2", CB_IN2), ("cb_sync", CB_SYNC), ("cb_sync2", CB_SYNC2),
             ("cb_mm_out_0", CB_OUT), ("cb_mm_partials_0", CB_PART if partials else CB_OUT)]
    defines = []
    if activation is not None:
        defines.append(("SFPU_ACTIVATION", "1"))
        named += [("activation_type", activation), ("activation_param0", 0), ("activation_param1", 0), ("activation_param2", 0)]
    if l1acc and n > 1:
        defines.append(("PACKER_L1_ACC", "1"))
    if fp32:
        defines.append(("FP32_DEST_ACC_EN", "1"))
    defines += [(f, "1") for f in flags]
    if kernels is not STOCK:
        named += [("n_extra", len(extra_ids)), ("cb_one", CB_ONE)] + [(f"cb_x{j}", i) for j, i in enumerate(extra_ids)]
        named += [(f"cb_x{j}", CB_OUT) for j in range(len(extra_ids), 3)]
    if ln is not None:
        named += ln_named

    in0_rt, in1_rt, comp_rt = [], [], []
    widths = [k_t] * n
    w_addr = w.buffer_address()
    for i, core in enumerate(core_list):
        nxt = dev.worker_core_from_logical_core(core_list[(i - 1) % n])
        in0_rt.append((core, [1, i, nxt.x, nxt.y, 1, 0] + widths))
        in1_rt.append((core, [1, w_addr, i]))
        comp_rt.append((core, [1, i] + widths))

    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=fp32,
                                       dst_full_sync_en=full_sync)
    if fp32 and partials:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_PART] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    dm = lambda proc, noc: ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc, noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
    kd = [
        ttnn.KernelDescriptor(kernel_source=kernels["in0"], core_ranges=cores, compile_time_args=in0_ct,
                              named_compile_time_args=[("cb_in0", CB_IN0), ("cb_in2", CB_IN2)], runtime_args=in0_rt,
                              config=dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default)),
        ttnn.KernelDescriptor(kernel_source=kernels["in1"], core_ranges=cores, compile_time_args=in1_ct,
                              named_compile_time_args=[("cb_in1", CB_IN1), ("cb_sync", CB_SYNC), ("cb_sync2", CB_SYNC2),
                                                       ("cb_remote", 31)], runtime_args=in1_rt,
                              config=dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default)),
        ttnn.KernelDescriptor(kernel_source=kernels["compute"], core_ranges=cores, compile_time_args=comp_ct,
                              named_compile_time_args=named, defines=defines, runtime_args=comp_rt, config=cfg),
    ]
    sem = [ttnn.SemaphoreDescriptor(id=0, core_ranges=cores, initial_value=0)]
    return ttnn.ProgramDescriptor(kernels=kd, semaphores=sem, cbs=cbs)


# ---- cross attention with keys/values resident on an "attention ring" (kernels/xattn_compute.cpp, xattn_io.cpp) ----
XA_CHUNK, XA_CHUNKS = 8, 6                      # key tiles per chunk (8 = accumulator capacity in 32-bit mode), chunks
XA_KEYS = XA_CHUNK * XA_CHUNKS * 32             # keys per head after padding (1536 >= 1500 encoder frames)
XA_FLAGS = ("XA_Z1", "XA_ROW_MOP", "XA_SFPU_NORM")


def xattn(dev, aring, peers, q, kt, v, kbias, one, ones2, *, fidelity=ttnn.MathFidelity.HiFi2, flags=XA_FLAGS):
    """ProgramDescriptor: q <- softmax(q @ KT) @ V, one head per core of `aring`.

    q      [1,1,1,20*64] width-sharded (2 tiles per core) on the layer ring whose cores are `peers` (NoC coordinates,
           same order as aring's cores). Each attention core fetches its head's two tiles, and writes tile row 0 of the
           result back into the same tiles (rows 1..31 of q are zero and stay zero).
    kt     [1,20,64,XA_KEYS] 8-bit, height-sharded on aring: keys transposed, already scaled by 1/sqrt(64).
    v      [1,20,XA_KEYS,64] 8-bit, height-sharded on aring.
    kbias  [1,20,1,XA_CHUNK*32] added to the scores of the last chunk (very negative on padding keys).
    one    1 tile per core with 1.0 at [0,0]; ones2: 2 tiles (8-bit) per core, the first all ones (XA_SFPU_NORM
           divides by the sum with SFPU operations, which needs the sum in every column; without that flag only
           column 0 is used).
    """
    cores = aring.cores
    CB_KT, CB_V, CB_KBIAS, CB_ONE, CB_ONES2, CB_P, CB_T, CB_Q, CB_O = range(9)
    nk = XA_CHUNK * XA_CHUNKS
    assert kt.shape[-1] == nk * 32 and v.shape[-2] == nk * 32
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    tcb = ttnn.cb_descriptor_from_sharded_tensor
    cbs = [tcb(CB_KT, kt), tcb(CB_V, v), tcb(CB_KBIAS, kbias), tcb(CB_ONE, one), tcb(CB_ONES2, ones2),
           _cb(CB_P, bf16, 2048, nk * 2048, cores), _cb(CB_T, f32, 4096, 3 * 4096, cores),
           _cb(CB_Q, bf16, 2048, 2 * 2048, cores), _cb(CB_O, bf16, 2048, 2 * 2048, cores)]
    named = [("cb_q", CB_Q), ("cb_kt", CB_KT), ("cb_v", CB_V), ("cb_kbias", CB_KBIAS), ("cb_one", CB_ONE),
             ("cb_ones2", CB_ONES2), ("cb_out", CB_O), ("cb_p", CB_P), ("cb_t", CB_T), ("n_chunks", XA_CHUNKS),
             ("chunk", XA_CHUNK)]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True,
                                       dst_full_sync_en=True)
    addr = q.buffer_address()
    kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/xattn_compute.cpp", core_ranges=cores, compile_time_args=[],
                                named_compile_time_args=named, defines=[(f, "1") for f in flags],
                                runtime_args=[(c, [0]) for c in aring.core_list], config=cfg),
          ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/xattn_io.cpp", core_ranges=cores, compile_time_args=[],
                                named_compile_time_args=[("cb_q", CB_Q), ("cb_out", CB_O)],
                                runtime_args=[(c, [p.x, p.y, addr, addr]) for c, p in zip(aring.core_list, peers)],
                                config=ttnn.DataMovementConfigDescriptor(
                                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default,
                                    noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC))]
    return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)


def center_rows(w):
    """W with the mean over its rows (the input dimension) removed from every column: x @ center_rows(W) equals
    (x - mean(x)) @ W, which is how the fused layer norm gets its mean subtraction for free."""
    return w - w.mean(dim=0, keepdim=True)


# ---- self attention with the key/value caches resident on the attention ring (kernels/sattn_compute.cpp, sattn_io.cpp)
SA_T = 256                                      # positions the caches hold: 8 key tiles, one accumulator load
SA_FLAGS = ("SA_ROW_MOP",)


def sattn(dev, aring, peers, qkv, kc, vc, mrow, one, ones, pos, *, fidelity=ttnn.MathFidelity.HiFi2, flags=SA_FLAGS):
    """ProgramDescriptor: self attention of one token, one head per core of `aring`.

    qkv    [1,1,1,20*192] width-sharded on the layer ring whose cores are `peers` (NoC coordinates, same order as
           aring's cores): per core [q | k | v] of its head, 2 tiles each, q already scaled by 1/sqrt(64). Each
           attention core fetches its head's tiles, stores k and v as row `pos` of its caches and writes tile row 0 of
           the attention output back into the q tiles.
    kc     [1,20,64,SA_T]  bfloat16, height-sharded on aring: key cache in the kernel's own tile order (see the kernel).
    vc     [1,20,SA_T,64]  bfloat16, height-sharded on aring: value cache.
    mrow   1 tile per core, scratch for the mask row; one: 1.0 at [0,0]; ones: a tile of ones (all bfloat16).
    pos    int32 tensor in DRAM, the position in element 0 (read on the device at every launch).
    Run with ttnn.generic_op([kc, vc, pos, qkv], descriptor).
    """
    cores = aring.cores
    CB_K, CB_V, CB_MROW, CB_ONE, CB_ONES, CB_P, CB_IN, CB_O, CB_POS = range(9)
    nt = kc.shape[-1] // 32
    assert nt <= 8 and vc.shape[-2] == nt * 32 and kc.shape[-2] == 64
    bf16 = ttnn.bfloat16
    tcb = ttnn.cb_descriptor_from_sharded_tensor
    cbs = [tcb(CB_K, kc), tcb(CB_V, vc), tcb(CB_MROW, mrow), tcb(CB_ONE, one), tcb(CB_ONES, ones),
           _cb(CB_P, bf16, 2048, nt * 2048, cores), _cb(CB_IN, bf16, 2048, 2 * 2048, cores),
           _cb(CB_O, bf16, 2048, 2 * 2048, cores), _cb(CB_POS, ttnn.uint32, 64, 64, cores)]
    named = [("cb_in", CB_IN), ("cb_pos", CB_POS), ("cb_k", CB_K), ("cb_v", CB_V), ("cb_mrow", CB_MROW),
             ("cb_one", CB_ONE), ("cb_ones", CB_ONES), ("cb_p", CB_P), ("cb_out", CB_O), ("n_tiles", nt)]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True,
                                       dst_full_sync_en=True)
    rt = [qkv.buffer_address(), kc.buffer_address(), vc.buffer_address(), mrow.buffer_address(), pos.buffer_address()]
    kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/sattn_compute.cpp", core_ranges=cores, compile_time_args=[],
                                named_compile_time_args=named, defines=[(f, "1") for f in flags],
                                runtime_args=[(c, [0]) for c in aring.core_list], config=cfg),
          ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/sattn_io.cpp", core_ranges=cores,
                                compile_time_args=list(ttnn.TensorAccessorArgs(pos).get_compile_time_args()),
                                named_compile_time_args=[("cb_in", CB_IN), ("cb_pos", CB_POS), ("cb_out", CB_O),
                                                         ("n_tiles", nt)],
                                runtime_args=[(c, [p.x, p.y] + rt) for c, p in zip(aring.core_list, peers)],
                                config=ttnn.DataMovementConfigDescriptor(
                                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default,
                                    noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC))]
    return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)


# ---- cross attention, four score rows per tile (kernels/xattn4_compute.cpp, xattn4_io.cpp) ----
XA4_CHUNK = 6                                   # score tiles per accumulator load; 12 score tiles for 48 key tiles


def xattn4_consts(put, n_heads, s_enc, ones2=None):
    """Resident scratch/constant tiles of xattn4 (shared by all layers). put(host, dtype, columns per core) -> tensor
    height-sharded on the attention ring with 32 rows per core. ones2: reuse xattn()'s tensor instead of a new one."""
    nf = XA_KEYS // 32
    kb = torch.zeros(1, n_heads, 32, 64)        # key tiles nf-2, nf-1 are row 3 of the last two score tiles
    for t in range(2):
        first_pad = max(0, s_enc - (nf - 2 + t) * 32)
        kb[:, :, 3, t * 32 + first_pad:(t + 1) * 32] = -1.0e4
    e33 = torch.zeros(1, n_heads, 32, 32)
    e33[:, :, 3, 3] = 1.0
    o2 = torch.zeros(1, n_heads, 32, 64)
    o2[:, :, :, :32] = 1.0
    bf16 = ttnn.bfloat16
    return dict(qpad=put(torch.zeros(1, n_heads, 32, 96), bf16, 96),               # [zero tile | q tile 0 | q tile 1]
                ps=put(torch.zeros(1, n_heads, 32, (nf // 4 + 1) * 32), bf16, (nf // 4 + 1) * 32),   # score tiles + 1
                kb=put(kb, bf16, 64), e33=put(e33, bf16, 32),
                ones2=ones2 if ones2 is not None else put(o2, ttnn.bfloat8_b, 64))


def xattn4(dev, aring, peers, q, kt, v, c, *, fidelity=ttnn.MathFidelity.HiFi2, flags=("XA_ROW_MOP",)):
    """ProgramDescriptor: q <- softmax(q @ KT) @ V like xattn(), with four score rows per tile (see the kernel).
    q, kt, v as for xattn(); c = xattn4_consts(...). Run with ttnn.generic_op([kt, v, q], descriptor)."""
    cores = aring.cores
    CB_Q, CB_P, CB_KT, CB_V, CB_KB, CB_E33, CB_ONES2, CB_O, CB_SYNC = 0, 4, 8, 9, 10, 11, 12, 13, 14
    nf = XA_KEYS // 32
    ng = nf // 4
    assert kt.shape[-1] == nf * 32 and v.shape[-2] == nf * 32 and ng % XA4_CHUNK == 0
    tcb = ttnn.cb_descriptor_from_sharded_tensor
    cbs = [tcb(CB_Q + i, c["qpad"], address_offset=2048 - 32 * i, total_size=2 * 2048) for i in range(4)]
    cbs += [tcb(CB_P + i, c["ps"], address_offset=32 * i, total_size=ng * 2048) for i in range(4)]
    cbs += [tcb(CB_KT, kt), tcb(CB_V, v), tcb(CB_KB, c["kb"]), tcb(CB_E33, c["e33"]), tcb(CB_ONES2, c["ones2"]),
            _cb(CB_O, ttnn.bfloat16, 2048, 2 * 2048, cores), _cb(CB_SYNC, ttnn.uint32, 64, 64, cores)]
    named = [("cb_q", CB_Q), ("cb_p", CB_P), ("cb_kt", CB_KT), ("cb_v", CB_V), ("cb_kb", CB_KB), ("cb_e33", CB_E33),
             ("cb_ones2", CB_ONES2), ("cb_out", CB_O), ("cb_sync", CB_SYNC), ("n_key_tiles", nf), ("chunk", XA4_CHUNK)]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True,
                                       dst_full_sync_en=True)
    qa, pa = q.buffer_address(), c["qpad"].buffer_address()
    kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/xattn4_compute.cpp", core_ranges=cores, compile_time_args=[],
                                named_compile_time_args=named, defines=[(f, "1") for f in flags],
                                runtime_args=[(c_, [0]) for c_ in aring.core_list], config=cfg),
          ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/xattn4_io.cpp", core_ranges=cores, compile_time_args=[],
                                named_compile_time_args=[("cb_sync", CB_SYNC), ("cb_out", CB_O)],
                                runtime_args=[(c_, [p.x, p.y, qa, pa]) for c_, p in zip(aring.core_list, peers)],
                                config=ttnn.DataMovementConfigDescriptor(
                                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default,
                                    noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC))]
    return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)


# ---- whole decoder layer as one program (kernels/dl_compute.cpp, dl_io.cpp, da_compute.cpp, da_io.cpp) ----
# Vectors travel densely (2 bytes per value, read as 1x32 tiles): every core writes its 64 values into the gather
# buffers of the ring's cores, a tag word per sender tells the receivers that a stage's inputs are complete.
# Byte layout of a layer core's scratch area and of an attention core's scratch area. Source and destination of a NoC
# write must agree modulo 16 bytes, so the tag words (one per sender) are 16 bytes apart.
DL = dict(gs=0, ga=2560, gh=5120, os=15360, os_tag=15488, ox=15552, tag_s=16064, tag_a=16384, tag_h=16704, tmp=17024,
          dbg=17152, ps=17664, st=17920, sa=18304, sb=18368, size=18432)
# lnp (partial sums for the layer norms): ps = a core's own two sums (2 float32 tiles), st = the stream's tag slots
# (20 x 16 bytes [sum x^2, sum x, tag, 0], read as 3 float32 tiles), sa / sb = selector tiles (bfloat16 1x32)
#
# DL_W40=fc1: fc1 on 40 cores. Layers are paired (0-1, 2-3); core i of a ring holds the FIRST 4 of the 8 fc1 output
# tiles of its own layer's core i and the SECOND 4 of its partner layer's core i (w_fc1 / b_fc1 are stored that way,
# sram_fused.FusedLayer.enable_w40). While layer L runs, the cores of the partner ring P are "helpers" (a third core
# group of L's program): L's ring sends the stream before fc1 to them too, into P's ga area (idle while L runs) and the
# tag slots hst (an area only the helpers use: the "to next" stream of the previous layer lands in gs / st, so nothing
# a helper waits for can be left over by another program); the helpers compute the second half of L's h and send it
# straight to L's gh (+5120), with their own tags tag_h2. hdbg: the helpers' debug words (DL_DEBUG; in tag_s, which the
# lnp setting leaves unused).
#
# DL_W40=1: fc1 as above and q/k/v the same way: core i keeps tiles 0..2 of its own layer's 6 [q | k | v] tiles of head
# i and tiles 3..5 of the partner layer's (sram_fused.FusedLayer.enable_w40). The helpers' input is then the layer's
# INPUT stream, left by the program before: L - 1's "to next" (or, for layer 0, its own embedding stage) also goes to
# the partner of L (for L = 1 / 3 that is L - 1's own ring, whose ga area is dead by then), into the same ga / hst
# areas as the fc1 duty's (the duties never overlap: fc1's stream is sent after L's self attention, which needs the
# helpers' q/k/v). Ring core i sends q/k/v tiles 0..2 to bytes 0..191 of the attention core's inbox and the message
# number as before; helper i sends tiles 3..5 to bytes 192..383 and a tag into the attention core's word t1b.
# Stale tags: hst only ever receives a complete stream before its tag, and a program reads hst only after the
# program before it has finished, so a tag that is set twice (an `upto` run of the layers before) holds the newest data.
# W40_SHARED=1 (default): the helpers run the layer's own binaries (role in the runtime arguments) instead of
# binaries of their own (DL_HELPER).
W40_MODE = os.environ.get("DL_W40", "1")         # default: fc1 and q/k/v on 40 cores (0 / "": the layer on its own 20 cores)
assert W40_MODE in ("", "0", "fc1", "1"), W40_MODE
W40_FC1 = W40_MODE in ("fc1", "1")
W40_QKV = W40_MODE == "1"
W40 = W40_FC1 or W40_QKV
W40_SHARED = os.environ.get("W40_SHARED", "1") == "1"
if W40:
    DL.update(hst=18432, tag_h2=18816, size=19136, hdbg=DL["tag_s"])
# DL_LNS=K (default 1; 0 = off = the programs before; needs DL_W40=1, paired layers, n % 4 == 0): the layer norms of
# q/k/v, cross q and fc1 without their statistics on the critical path. K "stats cores" of layer L's program take the
# 20 partial-sum slots of the stream (the senders write theirs to them too: L - 1's "to next" / L's embedding stage
# for the q/k/v norm, L's own broadcasts for the other two), compute r and the mean exactly as ln_stats does (same
# bits) and write [r, mean] into word pair `rin` + 16 k (k = 0 q/k/v, 1 cross q, 2 fc1) of their share of L's ring
# cores and, for q/k/v and fc1, of the helpers. Those start the matmul at once; their math thread takes r (never 0)
# from there after it and clears the word (dl_compute.cpp remote_r). Every r a program sends is taken in the same
# program (kv-only programs: q/k/v only).
# Stats cores (default): K of L's own ATTENTION cores (core j * 20 / K serves ring cores / helpers j * 20 / K ..),
# idle whenever a norm's statistics are wanted (before message 1, between the self-attention result and message 2,
# after the cross-attention result) and in the program anyway. Slots in area `lst` + 384 L of their scratch area
# (shared by the layers; one area per layer, so a slot set left by an `upto` run is complete and newest when read, as
# hst above); kernels da_compute.cpp / da_io.cpp (define DA_LNS).
# DL_LNS_RING=1 (slower, kept for reference): K cores of ring S = layers[n - 1 - L] (another pair's ring, idle while
# L runs; sram_decoder.py sets L.stats) run the layer's binaries in role 2, slots in their hst area (only used while
# ring S is a helper: programs partner(S) - 1 and partner(S), never L - 1 or L), debug words sdbg. Same bits, but one
# more core range per program, whose binaries are written at every launch: +1.1 - 1.6 us between the layers
# (w40gap_probe.py), which ate a third of the gain.
LNS_K = int(os.environ.get("DL_LNS", "1")) if W40_QKV else 0
LNS_RING = os.environ.get("DL_LNS_RING", "0") == "1"
assert LNS_K in (0, 1, 2, 5, 10), LNS_K
if LNS_K:
    DL.update(sdbg=DL["tag_s"] + 160, rin=DL["tag_s"] + 256)
    assert DL["rin"] + 48 <= DL["tag_a"]
# DA_TAGW=1 (earlier default; now 4, see below): each attention result travels with its tag in ONE write (data and tag were two writes per ring
# core). The receivers' area gat holds per sender 160 bytes [tile 0 (64) | 16 unused | tile 1 (64) | tag word, 12 unused]
# instead of the dense 128 bytes in ga; cb_ga reads it as 1x32 tiles with a page of 80 bytes (same values, same
# bits). The attention core stages the same 160 bytes at aoff_oa (its tag word at +144 always 1, set once), so a
# write's last 16 bytes carry the tag; the receiver waits for and clears the tags at gat + 160 c + 144 exactly as
# it did those at tag_a (same set / clear events, so the stale-tag argument of tag_a holds unchanged). One write on
# one NoC and one static virtual channel: its bytes arrive in order, the tag last. ga keeps its other use (the
# helpers' stream input, DL_W40).
# DA_TAGW=2 / 3 (NoC ordering audit, 2026-12-13): the 160-byte slot polls the last 16-byte unit of a write, which the
# documentation does not allow (Blackhole's receiving NIU writes a packet's 16-byte units in four streams, stream =
# address / 16 mod 4, ordered only within a stream; tagw_probe.py saw the unit below the tag's stale). Instead the slot
# is 192 bytes [tile 0 (64) | tile 1 (64) | four 16-byte units with a tag word each]: the last unit of every stream of
# the packet carries a tag, and a receiver that has seen all four has (by the in-stream order) every byte of the slot.
# cb_ga reads the slots as 1x32 tiles with the 64-byte page of the dense layout; the compute kernel takes tile
# 3 c + t for K step 2 c + t (dl_compute.cpp DA_TAGW >= 2: same tiles, same order, same bits). 3840 bytes per ring core
# (640 more than the 160-byte slots; the arena's 4096 for gat still holds them). 2: tags 1, waited for and cleared as
# in 1. 3: the tag is the message number (1 self attention, 2 cross attention: they alternate in every slot, so a
# receiver waiting for one never sees it left from before) - no clearing, and the wait polls only the slots not yet
# complete. 4: as 3, the wait reads the tag of the packet's last unit first (the cost of 3 / 4, +2.1 us per token, is
# the 60 extra tag reads per wait; dl_io.cpp).
# 6: the slots, tags and sender as in 3 / 4, but the receiver's data movement kernel does not wait: it lets the compute
# kernel start the stage at once, and the compute kernel's UNPACK thread - the slots' only reader - polls the four tags
# of slot c (== the message number) immediately before it issues the unpack of slot c's first tile (dl_compute.cpp rm_k,
# gat_tag_rel). The check of slot 0 is the only one on the critical path; the others overlap the unpacks before them.
# Same tags, same set events, no clearing: the generation argument of 3 holds unchanged (each receive's check observed
# all four tags of every slot at the number it waited for, and the next write into a slot is the other number, sent
# only after that slot was consumed).
# 7: as 6, but the tags are checked by the receiver's data movement kernel AFTER it has let the compute kernel start
# the stage: it checks slots 0, 1, .. 19 in order (all four tags == the message number) and after slot c stores
# 32 kind + c + 1 into the word tag_a (unused with DA_TAGW); the unpack thread unpacks slot c only after it has read a
# value in 32 kind + c + 1 .. 32 kind + 20 there (dl_io.cpp verify_a, dl_compute.cpp rm_k). The 80 tag reads run beside
# the unpacks instead of before them. The word goes 0 / 84 (previous program) -> 33..52 -> 65..84 in every program
# that receives (a kv-only program receives nothing and leaves it): a value left over is never in the range a wait needs.
# (7, default since 2026-12-13 night: gapx k2 ja 143.3 - 143.9 / en 177.6 - 177.8 us per token against 149.0 - 149.3 /
# 182.9 - 183.3 with 4 at pads 0 .. 768; DA_TAGW=4 = the form before, the same binaries)
TAGW_MODE = int(os.environ.get("DA_TAGW", "7") or "0")   # (earlier defaults: 1, then 4)
assert TAGW_MODE in (0, 1, 2, 3, 4, 6, 7), TAGW_MODE
TAGW = TAGW_MODE >= 1
TAGW_SLOT = 192 if TAGW_MODE >= 2 else 160
if TAGW:
    DL.update(gat=DL["size"], size=DL["size"] + 20 * TAGW_SLOT)
# DA_Q4=1 (audit): message 2 (the cross-attention query, 128 B) was one write of 144 B whose last unit held the message
# number - the pattern above. Now 192 B with the number in word 0 of each of the four units behind the values (inbox
# bytes 128..191, which hold key values of message 1 before: the attention core clears all four after message 1).
# Without DL_W40=1 message 1 (384 B, one write of 400) likewise becomes 448 B, number in the four units at 384..447.
Q4 = os.environ.get("DA_Q4", "1") == "1"                 # (earlier default: 0)
# DA_M1=1 (audit; needs DL_W40=1): message 1 as one write per sender instead of data + number: the ring core sends its
# 192 B of [q | k] and four units carrying the number (256 B) to inbox bytes 0..255, the helper its 192 B and four
# units to 256..511 (the attention core waits for all eight). The staging area oa moves to 512.
M1 = os.environ.get("DA_M1", "1" if W40_QKV else "0") == "1"     # (earlier default: 0)
# DL_SACK=1 (audit, measurement): every remaining "data, then tag" pair (stream + partial-sum slot, hidden vector +
# tag, message 1 + number, helper outputs + tags) sends its tag only after the data writes are acknowledged - the
# documented way to order two writes (Ordering.md "Stronger ordering"); what it costs per token.
SACK = os.environ.get("DL_SACK", "0") == "1"
# DL_S192=1 (audit, MEASUREMENT ONLY: +3840 B of arena per core): the stream to the own ring as one 192-byte write
# per receiver [128 B of values | the four units at os_tag (word 2 of each = 1)] into 192-byte slots gs3 instead of
# 128 B into gs + the 12-byte slot into st; the ring cores read cb_gs from gs3 (tile 3 c + t for K step 2 c + t, as
# DA_TAGW=2) and wait for four tags per slot. The helpers' input keeps its two writes. Needs DL_LNS on attention
# cores and DL_BTAG bit 2 (layer boundaries send data only, into gs3).
S192 = os.environ.get("DL_S192", "0") == "1"
if S192:
    DL.update(gs3=DL["size"], size=DL["size"] + 3840)
# DL_BTAG=1 (default): no stream sends that nobody needs (kernels/dl_io.cpp DL_BTAG, bits per program):
#   1  the last layer's final-norm round sends the 20 partial-sum slots only, not the 128 B of data (the norm reads
#      cb_st and each core's own cb_os, never cb_gs). Any layer program with lnp.
#   2  layer boundaries: L's "to next" sends the stream data to L + 1's ring and q/k/v helpers without slot / tag, and a
#      layer program without `first` (layers 1..n-1, kv-only included) waits for none (ring: gs / st, helpers: ga /
#      hst): the program before ended only after all its writes were acknowledged, and the next program starts after
#      it. Only with DL_LNS on attention cores and W40_SHARED (else the boundary's partial sums are read on the ring
#      (DL_LNS=0) or by helper binaries without DL_LNS (W40_SHARED=0), or the stats cores share hst with the helpers
#      (DL_LNS_RING=1), where a slot set left by an `upto` run would then reach the fc1 helper's wait). The slot to the
#      next layer's stats core stays. Stale tags: with bit 2 no program leaves a gs / st / hst tag set (every remaining
#      sender's tags are waited for and cleared in its own program; kv-only programs send no stream), so every wait that
#      remains sees only tags of its own program.
BTAG = os.environ.get("DL_BTAG", "1") == "1"
# DL_RVALID=1 (default; with DL_LNS on attention cores): the stats core sets word 3 of the 16-byte [r, mean, -, valid]
# it sends, the ring cores / helpers poll and clear that word instead of taking r != 0 as "arrived" (same write)
RVALID = os.environ.get("DL_RVALID", "1") == "1"
BTAG_DELAY = os.environ.get("DL_BTAG_DELAY")     # test only: odd ring cores send "to next" this many ticks late
# DL_PROG (bits; 0 = off): progressive release of the ring cores' gathers, as DA_TAGW=7 does for the attention
# results. The data movement kernel lets the compute stage start at once, then checks the senders' tags in the order the
# stage consumes their pieces (the same arrival test as before, per piece: data, then its tag in a second write -
# unchanged), clears each tag it has seen and stores 64 id + (pieces checked) into the word tag_a + 16 (unused
# with DA_TAGW); the unpack thread unpacks piece c only after it has read a value in 64 id + c + 1 .. 64 id + n there
# (kernels/dl_io.cpp prog_tags, dl_compute.cpp rm_k). In a program the word goes 0 -> 65..84 (cq) -> 129..148 (fc1) ->
# 193..232 (fc2's h, h2): a value left by an earlier gather is outside every later gather's range; after fc2's stage the
# data movement kernel sets it back to 0 (the next program on the core starts after this one has ended).
#   1  fc2's input: id 3, the 20 first halves of h (tag_h; tiles 4 j .. 4 j + 3 of cb_gh), then (DL_W40) the helpers'
#      20 second halves (tag_h2, pieces 20..39; without DL_W40 tag_h covers both halves of sender j).
#   2  the streams before the cross-q norm (id 1) and fc1 (id 2): sender j's 128 B = K tiles 2 j, 2 j + 1, checked by
#      its stream slot's tag. Only with DL_LNS (otherwise the norm's statistics read all slots before the matmul).
# (3 = default since 2026-12-13 night: gapx k2 ja 142.4 - 142.8 / en 176.5 - 176.9 us per token against 143.7 - 143.8 /
# 177.6 - 177.8 off at pads 512 .. 768; k1 -4.6 us; DL_PROG=0 = as before)
# Margin of the unchanged arrival test: a sender issues the data to all 20 cores, then the 20 tags (noc_fan.h), so a
# core's tag is issued about half a broadcast (0.5 us, 700 - 800 cycles) after its data; the largest reordering seen in
# the probe is 72 cycles (within one write). DL_PROG removes only the receiver's part of the margin (tag seen -> first
# read: about 500 cycles before, tens now). The documented order (DL_SACK=1: tags after the data's acknowledgement) is
# not hidden by the progressive release: k2 ja 145.7 - 146.0 with DL_SACK=1 DL_PROG=3 against 142.8 (146.4 - 146.8
# with DL_SACK=1 DL_PROG=0), en 179.9 against 176.8.
PROG = int(os.environ.get("DL_PROG", "3") or "0")
assert PROG in (0, 1, 2, 3), PROG
# DL_LATE="<ticks>[:<core>]" (test only): ring core <core> (default 19) starts each of its stream / h broadcasts, and
# helper <core> its h2 send, this many ticks late (kernels/dl_io.cpp)
DL_LATE_DEF = []
if os.environ.get("DL_LATE"):
    _l = (os.environ["DL_LATE"].split(":") + ["19"])[:2]
    DL_LATE_DEF = [("DL_LATE", str(int(_l[0]))), ("DL_LATE_IDX", str(int(_l[1])))]
# DA_LATE="<ticks>[:<core>[:<kinds>]]" (test only, kernels/da_io.cpp): attention core <core> (default 19) sends its
# attention result(s) (kinds: bit 0 self, bit 1 cross; default 3) this many wall-clock ticks late - the receivers must
# still consume the new result (proof that the tag check, not timing, orders the slot's read after its write)
LATE_DEF = []
if os.environ.get("DA_LATE"):
    _l = (os.environ["DA_LATE"].split(":") + ["19", "3"])[:3]
    LATE_DEF = [("DA_LATE", str(int(_l[0]))), ("DA_LATE_IDX", str(int(_l[1]))), ("DA_LATE_KINDS", str(int(_l[2])))]
# DL_BIAS5=1 (default; with DL_W40=1, paired layers, not DL_MM_LOFI - sram_decoder.py decides, sram_fused.pack_bias):
# every bias a ring core adds (own q/k/v 3 tiles, as helper 3, own fc1 4, as helper 4, out 2, cross q 2, cross out 2,
# fc2 2; on the last ring also the final norm's gamma and beta, 2 each) is row 0 of 32x32 bfloat16 tiles whose other
# 31 rows are zeros (22 tiles = 45,056 B per core, + 8,192 B gamma / beta and the 4,096 B c_final, which only the per-op
# path reads, on the last ring). Packed: each part is ROW k (BPACK_ROWS) of a 5-tile strip per core - rows 0..15 of
# tiles 0..3, the 1x32 selectors in tile 4 (DL_BSEL below) - 10,240 B per core: 34,816 B back on rings 0-2, 47,104 B on
# the last ring. The CBs keep their page, tile shape, size and the tile indices the kernels read (the helpers' q/k/v
# from tile 3, fc1 from tile 4): they are cut from a base view that starts BPACK_PRE tiles before the strip.
BIAS5 = os.environ.get("DL_BIAS5", "1") == "1"
BPACK_PRE, BPACK_TILES = 4, 5
# (row, first strip tile) of each part: own q/k/v, helper q/k/v, own fc1, helper fc1, out | cross q, cross out | fc2,
# gamma | beta
BPACK_ROWS = dict(qkv=(0, 0), qkv_h=(1, 0), fc1=(2, 0), fc1_h=(3, 0), o=(4, 0), cq=(4, 2), co=(5, 0), fc2=(5, 2),
                  gamma=(6, 0), beta=(6, 2))
if os.environ.get("DL_BIAS5_DBG", "") in ("row0", "row0j", "row0j1", "row0j2") or os.environ.get("DL_BIAS5_DBG", "").startswith("one:"):    # diagnostic: every part in row 0 of tiles of its own (no row offsets)
    BPACK_TILES = 27
    BPACK_ROWS = dict(qkv=(0, 0), qkv_h=(0, 3), fc1=(0, 6), fc1_h=(0, 10), o=(0, 14), cq=(0, 16), co=(0, 18), fc2=(0, 20),
                      gamma=(0, 22), beta=(0, 24))
if os.environ.get("DL_BIAS5_DBG", "").startswith("one:"):   # diagnostic: row-0 layout, one part at row k of its tiles
    _, _k, _r = os.environ["DL_BIAS5_DBG"].split(":")
    BPACK_ROWS[_k] = (int(_r), BPACK_ROWS[_k][1])
elif os.environ.get("DL_BIAS5_DBG") == "even":  # diagnostic: rows at 64-byte offsets only
    BPACK_ROWS = dict(qkv=(0, 0), qkv_h=(2, 0), fc1=(4, 0), fc1_h=(6, 0), o=(8, 0), cq=(8, 2), co=(10, 0), fc2=(10, 2),
                      gamma=(12, 0), beta=(12, 2))
# DL_BSEL (how the strip is read; kernels/dl_compute.cpp): the bias CBs start at the strip's tiles and the bias
# product's in0 is a 1x32 selector with 1.0 at element k instead of the 1.0 tile, so its row 0 is row k of the bias
# tiles: the same products as before (1.0 x the bias, 0 x the other rows). Rows 16..31 of every bias tile must stay
# zero: with junk there the result changes, with junk in rows 1..15 it does not (DL_BIAS5_DBG=row0j2 / row0j1,
# dl_test.py ja5: 338 of 338 / 0 of 338 comparisons differ) - presumably the in0 operand's columns 16..31 are not
# clean when in0 is read as a 1x32 tile. A CB with a row offset (32 k bytes into a tile, no kernel change) is exact
# only while its view's rows 16..31 are zero, which a packed strip cannot give (DL_BIAS5_DBG=rows-style layouts
# above: 338 / 338 differ). DL_BIAS5_DBG (diagnostics only): such row-offset CBs, no selectors, the layouts above.
BSEL = BIAS5 and not os.environ.get("DL_BIAS5_DBG")
BSEL_CB = 32
if BSEL:
    BPACK_TILES = 5                              # 4 tiles of bias rows (rows 0..15 only) + the selectors' tile
    assert max(k_ for k_, _ in BPACK_ROWS.values()) < 16 and max(c0 for _, c0 in BPACK_ROWS.values()) <= 2
# tiles of the base view the CBs are cut from: the longest CB (fc1, 8 tiles from the strip's first tile) + a row offset
BPACK_NB = max(BPACK_PRE + c0 - (4 if k_ == "fc1_h" else 3 if k_ == "qkv_h" else 0)
               + dict(qkv=6, qkv_h=6, fc1=8, fc1_h=8).get(k_, 2) for k_, (r_, c0) in BPACK_ROWS.items()) + 1


def dl_init():
    """Initial content of a layer core's scratch area (int32 words): zeros and the two selector tiles."""
    import torch
    w = torch.zeros(DL["size"] // 4, dtype=torch.int32)
    w[DL["sa"] // 4:DL["sa"] // 4 + 16:2] = 0x3F80              # bfloat16 1.0 at elements 0, 4, 8, ..
    w[DL["sb"] // 4:DL["sb"] // 4 + 16:2] = 0x3F80 << 16        # .. and at elements 1, 5, 9, ..
    return w
# The GELU of the decoder's fc1 by kernels/gelu_p8.h (DL_GELU_P8=0: tt-metal's exact routine, 1.7 us per layer more)
GELU_DEF = [("DL_GELU_P8", "1")] if os.environ.get("DL_GELU_P8", "1") == "1" else []
FAN_DEF = [("FAN_NOCS", os.environ.get("FAN_NOCS", "2"))]       # kernels/noc_fan.h
# DL_WOUT=1 (default): dl_io.cpp / da_io.cpp reuse a buffer they wrote from (the fc1 duty's output OX after message 1,
# cb_r after the r broadcast) only when the NIU has read those writes out of L1 (the outgoing counter of transaction
# id 0, kernels/noc_fan.h DL_SRC_LEFT, kernels/noc_out.h), not after noc_async_writes_flushed(), whose counter the NoC
# documentation increments before those reads are complete. DL_WOUT=0: as before (no define, the same binaries).
# DL_WOUT=2: measurement only (tt-metal's noc_async_write_flushed_with_trid(0); larger binaries).
WOUT = os.environ.get("DL_WOUT", "1")
WOUT_DEF = [("DL_WOUT", WOUT)] if WOUT in ("1", "2") else []
TAGW_DEF = [("DA_TAGW", str(TAGW_MODE))] if TAGW else []        # (TAGW: see DL above)
TAGW_CDEF = [("DA_TAGW", str(TAGW_MODE))] if TAGW_MODE >= 2 else []      # compute kernel: cb_ga's tile index map
Q4_DEF = ([("DA_Q4", "1")] if Q4 else []) + ([("DA_M1", "1")] if M1 else []) + ([("DL_SACK", "1")] if SACK else [])
S192_DEF = [("DL_S192", "1")] if S192 else []
# DL_MM_LOFI=1 / 2: weight matmuls of the layer with one multiplier pass (1: q/k/v and fc1, 2: all six; those weights
# are rounded to 5 bits by sram_decoder.py). r1 / r2: only that rounding, two passes.
LOFI_DEF = [("DL_MM_LOFI", os.environ["DL_MM_LOFI"])] if os.environ.get("DL_MM_LOFI", "0") in ("1", "2") else []
DA = dict(ib=0, t1=384, t2=128, oa=448, oa_tag=576, dbg=1024, size=2048)  # inbox: values first, the message number behind them
if W40_QKV:
    DA["t1b"] = 640                             # the helper's tag of message 1 (DL_W40=1)
assert not M1 or W40_QKV, "DA_M1 needs DL_W40=1"
if M1:
    DA["oa"] = 512                              # (DA_M1: the inbox spans 0..511)
if LNS_K and not LNS_RING:                      # DL_LNS on the attention cores: 4 layers' slot areas, selector tiles, debug
    DA.update(lst=2048, sa=3584, sb=3648, sdbg=3712, size=3840)


def da_init():
    """Initial content of an attention core's scratch area (int32 words): zeros (and the selector tiles, DL_LNS)."""
    import torch
    w = torch.zeros(DA["size"] // 4, dtype=torch.int32)
    if "sa" in DA:
        w[DA["sa"] // 4:DA["sa"] // 4 + 16:2] = 0x3F80
        w[DA["sb"] // 4:DA["sb"] // 4 + 16:2] = 0x3F80 << 16
    return w


def _alias(cb, tensor, off, nbytes, dtype=ttnn.bfloat16, page=64, tile=(1, 32), cores=None):
    """Circular buffer `cb` over `nbytes` of a resident tensor starting `off` bytes in, with its own tile shape
    (cores: only on those cores of the tensor's)."""
    d = ttnn.cb_descriptor_from_sharded_tensor(cb, tensor, address_offset=off, total_size=nbytes)
    d.format_descriptors = [ttnn.CBFormatDescriptor(cb, dtype, page, ttnn.TileDescriptor(*tile))]
    if cores is not None:
        d.core_ranges = cores
    return d


def _bias_cb(cb, L, key, tensor, ntiles, w0=0):
    """CB of a bias / gamma / beta: the tensor itself, or (DL_BIAS5, L.bpack) its row in L's strip, read from tile w0
    on (as the kernel reads it), the CB `ntiles` tiles long as before."""
    pk = getattr(L, "bpack", None)
    if pk is None:
        return ttnn.cb_descriptor_from_sharded_tensor(cb, tensor)
    k, c0 = BPACK_ROWS[key]
    off = (BPACK_PRE + c0 - w0) * 2048 + (0 if BSEL else 32 * k)
    assert 0 <= off and off + ntiles * 2048 <= pk.nbytes and k < 16
    return _alias(cb, pk.base, off, ntiles * 2048, page=2048, tile=(32, 32))


def _bsel(L):
    """DL_BSEL: (CB of L's selectors, named compile-time args with the row of every part)."""
    cb = _alias(BSEL_CB, L.bpack.base, (BPACK_PRE + BPACK_TILES - 1) * 2048, 1024, page=64, tile=(1, 32))
    return cb, [("cb_sel", BSEL_CB)] + [(f"sel_{k}", r_) for k, (r_, _) in BPACK_ROWS.items()]


def layer_program(dev, L, pos, *, first=None, last=None, nxt=None, fidelity=ttnn.MathFidelity.HiFi2,
                  at_fidelity=ttnn.MathFidelity.HiFi2, debug=False, lnp=False, kv_only=False):
    """ProgramDescriptor: one token through one decoder layer (20 layer cores + the 20 attention cores).

    L      the layer (sram_fused.FusedLayer with enable_merged done): ring, weights, biases, scratch areas.
    pos    int32 tensor in DRAM, the position in element 0.
    first  dict(tok=, embed=, pembed=): this layer starts from the token (row `tok` of embed + row `pos` of pembed, both
           row-major bfloat16 tables in DRAM); otherwise its stream gather buffer was filled by the previous layer.
    last   dict(gamma=, beta=, y=): the final layer norm is applied and written to y (bfloat16 tiles in DRAM; with
           rep=n: y is row major [.., n, 1280] and every row gets the dense vector - what vocab_prog.py reads);
           otherwise nxt = the next layer (its ring receives the stream).
    lnp    layer-norm statistics from per-core partial sums that travel with the stream (kernel define DL_LNP; every
           layer of a step must use the same setting); "hifi2": the partial sums' products at HiFi2 instead of HiFi4.
    """
    import struct
    bits = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
    r, ar = L.r, L.ar
    bf16, f32, u32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
    tcb = ttnn.cb_descriptor_from_sharded_tensor
    noc = lambda c: dev.worker_core_from_logical_core(c)
    sc, asc = L.sc, L.xc["asc"]

    # ---- layer cores
    (GS, GA, GH, OS, OX, ONE, ONES, IDENT, R, RX, TX, WQKV, WO, WCQ, WCO, WFC1, WFC2A, WFC2B, BQKV, BO, BCQ, BCO, BFC1,
     BFC2, Y, GAMMA, BETA, E, PS, ST, SA, SB) = range(32)
    lc = r.cores
    cbs = [_alias(GS, sc, DL["gs3"], 3840) if S192 else _alias(GS, sc, DL["gs"], 2560),
           (_alias(GA, sc, DL["gat"], 3840) if TAGW_MODE >= 2 else _alias(GA, sc, DL["gat"], 3200, page=80)) if TAGW
           else _alias(GA, sc, DL["ga"], 2560),
           _alias(GH, sc, DL["gh"], 10240),
           _alias(OS, sc, DL["os"], 128), _alias(OX, sc, DL["ox"], 512),
           tcb(ONE, L.one), tcb(ONES, L.ones), tcb(IDENT, L.ident),
           ttnn.CBDescriptor(total_size=256, core_ranges=lc, format_descriptors=[
               ttnn.CBFormatDescriptor(R, f32, 128, ttnn.TileDescriptor(1, 32))]),
           _cb(RX, u32, 64, 4 * 64, lc), _cb(TX, u32, 64, 4 * 64, lc)]
    for i, k in ((WQKV, "w_qkv"), (WO, "w_o"), (WCQ, "w_cq"), (WCO, "w_co"), (WFC1, "w_fc1"), (WFC2A, "w_fc2a"), (WFC2B, "w_fc2b")):
        cbs.append(tcb(i, L.w[k]))
    for i, k, n in ((BQKV, "qkv", 6), (BO, "o", 2), (BCQ, "cq", 2), (BCO, "co", 2), (BFC1, "fc1", 8), (BFC2, "fc2", 2)):
        cbs.append(_bias_cb(i, L, k, getattr(L, "b_" + k, None), n))
    bsel = BSEL and getattr(L, "bpack", None) is not None
    if bsel:
        cb_, nm_ = _bsel(L)
        cbs.append(cb_)
    named = [("cb_gs", GS), ("cb_ga", GA), ("cb_gh", GH), ("cb_os", OS), ("cb_ox", OX), ("cb_one", ONE), ("cb_ones", ONES),
             ("cb_i", IDENT), ("cb_r", R), ("cb_rx", RX), ("cb_tx", TX), ("cb_wqkv", WQKV), ("cb_wo", WO), ("cb_wcq", WCQ),
             ("cb_wco", WCO), ("cb_wfc1", WFC1), ("cb_wfc2a", WFC2A), ("cb_wfc2b", WFC2B), ("cb_bqkv", BQKV), ("cb_bo", BO),
             ("cb_bcq", BCQ), ("cb_bco", BCO), ("cb_bfc1", BFC1), ("cb_bfc2", BFC2), ("cb_y", Y), ("cb_gamma", GAMMA),
             ("cb_beta", BETA), ("cb_e", E), ("ln_inv_n", bits(1.0 / 1280)), ("ln_eps", bits(1e-5)),
             ("cb_ps", PS), ("cb_st", ST), ("cb_sa", SA), ("cb_sb", SB)]
    defines, io_ct, io_rt_extra, y_off = [], [], [], 0
    if bsel:                                     # DL_BSEL: selector CB and the rows of the parts (dl_compute.cpp)
        named = named + nm_
        defines.append(("DL_BSEL", "1"))
    if TAGW_MODE == 6:                           # DA_TAGW=6: the slots' first tag word relative to compute runtime arg 0
        named = named + [("gat_tag_rel", DL["gat"] + 128 - DL["dbg"])]
    if TAGW_MODE == 7:                           # DA_TAGW=7: the "slots checked" word (tag_a) relative to runtime arg 0
        named = named + [("ga_vw_rel", (DL["tag_a"] - DL["dbg"]) & 0xFFFFFFFF)]
    # kv_only (first, last, nxt None): the layer only up to its self-attention key/value cache rows - norm + q/k/v on
    # the ring, message 1 to the attention cores, which write the k/v rows (and query and mask row, as the full
    # program) and stop: no attention, no result back, nothing after (defines DL_KV_ONLY / DA_KV_ONLY). For the
    # prompt steps whose last-layer output nothing reads.
    assert not kv_only or (first is None and last is None and nxt is None)
    if kv_only:
        defines.append(("DL_KV_ONLY", "1"))
    if lnp:
        defines.append(("DL_LNP", "1"))
        if lnp == "hifi2":
            defines.append(("DL_LNP_PFID", "HiFi2"))
        cbs += [_alias(PS, sc, DL["ps"], 256, dtype=f32, page=128), _alias(ST, sc, DL["st"], 384, dtype=f32, page=128),
                _alias(SA, sc, DL["sa"], 64), _alias(SB, sc, DL["sb"], 64)]
    if first is not None:
        defines.append(("DL_FIRST", "1"))
        cbs.append(ttnn.CBDescriptor(total_size=256, core_ranges=lc, format_descriptors=[
            ttnn.CBFormatDescriptor(E, bf16, 64, ttnn.TileDescriptor(1, 32))]))
        for t in (first["tok"], pos, first["embed"], first["pembed"]):
            io_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        io_rt_extra += [first["tok"].buffer_address(), pos.buffer_address(), first["embed"].buffer_address(),
                        first["pembed"].buffer_address()]
    if last is not None:
        defines.append(("DL_LAST", "1"))
        if last.get("rep"):                      # dense: the packer writes two 1x32 tiles (same kernel code)
            defines.append(("DL_YD", str(last["rep"])))
            cbs.append(ttnn.CBDescriptor(total_size=128, core_ranges=lc, format_descriptors=[
                ttnn.CBFormatDescriptor(Y, bf16, 64, ttnn.TileDescriptor(1, 32))]))
        else:
            cbs.append(_cb(Y, bf16, 2048, 2 * 2048, lc))
        cbs += [_bias_cb(GAMMA, L, "gamma", last["gamma"], 2), _bias_cb(BETA, L, "beta", last["beta"], 2)]
        y_off = len(io_ct)
        io_ct += list(ttnn.TensorAccessorArgs(last["y"]).get_compile_time_args())
        io_rt_extra += [last["y"].buffer_address()]
    nr = r if nxt is None else nxt.r
    nsc = sc if nxt is None else nxt.sc
    xy = lambda ring: [(p.y << 6) | p.x for c in ring.core_list for p in (noc(c),)]      # NOC_XY_COORD (kernels/noc_fan.h)
    a_noc = [noc(c) for c in ar.core_list]
    assert len({t.buffer_address() % 16 for t in (sc, nsc, asc)}) == 1 and (first is None or sc.buffer_address() % 64 == 0)
    io_named = [("cb_rx", RX), ("cb_tx", TX), ("cb_y", Y), ("cb_e", E), ("y_args_offset", y_off)] + \
               [(f"off_{k}", v) for k, v in DL.items()]
    # helpers (the partner ring): fc1 duty (not in the kv-only program of a prompt step, which stops after q/k/v),
    # q/k/v duty; W40N: this layer's "to next" also feeds the next layer's q/k/v helpers
    paired = getattr(L, "partner", None) is not None             # (not paired - no lnp, odd layer count: as with DL_W40=0)
    fc1h = W40_FC1 and not kv_only and paired
    qkvh = W40_QKV and paired
    w40 = fc1h or qkvh
    w40n = qkvh and nxt is not None
    P = L.partner if w40 else None
    NP = nxt.partner if w40n else None
    # DL_LNS: this layer's stats cores (and the next layer's, which get the stream this layer leaves)
    lns = LNS_K and qkvh and getattr(L, "stats", None) is not None
    lnsn = lns and nxt is not None
    SR = L.stats if lns else None
    NSR = nxt.stats if lnsn else None
    lnsa = lns and not LNS_RING                  # the stats cores are attention cores
    lst = lambda l_: asc.buffer_address() + DA["lst"] + 384 * l_.lidx
    w40_args, w40_tail = [], []
    if w40:
        assert P is not None and lnp, "DL_W40 needs the layers paired (SramDecoder) and lnp"
        defines += ([("DL_W40", "1")] if fc1h else []) + ([("DL_W40Q", "1")] if qkvh else []) + ([("DL_W40N", "1")] if w40n else [])
        psc = P.sc
        assert psc.buffer_address() % 16 == sc.buffer_address() % 16
        w40_args = [psc.buffer_address()] + ([NP.sc.buffer_address()] if w40n else [])
        # the partner ring's coordinates (and the next layer's partner's) behind everything else
        n_head = 1 + 2 * len(r.core_list) + 5 + len(w40_args)
        io_named.append(("w40_part", n_head + len(io_rt_extra)))
        w40_tail = xy(P.r)
        if w40n:
            io_named.append(("w40_npart", n_head + len(io_rt_extra) + len(r.core_list)))
            w40_tail += xy(NP.r)
        if qkvh:
            io_named.append(("aoff_t1b", DA["t1b"]))
    # DL_LNS: [hst address of this layer's stats ring, of the next layer's] + the stats cores' coordinates (K each)
    # behind everything else
    lns_tail, s_cores = [], []
    if lns:
        K = LNS_K
        pick = lambda R_: [R_.r.core_list[j * (len(r.core_list) // K)] for j in range(K)]
        if lnsa:
            pick = lambda R_: [ar.core_list[j * (len(r.core_list) // K)] for j in range(K)]
        s_cores = pick(SR)
        defines += [("DL_LNS", str(K))] + ([("DL_LNSN", "1")] if lnsn else [])
        io_named.append(("cb_r", R))
        for t in (SR.sc, asc) + ((NSR.sc,) if lnsn else ()):
            assert t.buffer_address() % 16 == sc.buffer_address() % 16 == 0
        if lnsa:
            assert DA["lst"] + 384 * (max(L.lidx, nxt.lidx if lnsn else 0) + 1) <= DA["sa"], "DL_LNS: 4 layers' slot areas"
            lns_tail = [lst(L)] + ([lst(nxt)] if lnsn else [])
        else:
            lns_tail = [SR.sc.buffer_address() + DL["hst"]] + ([NSR.sc.buffer_address() + DL["hst"]] if lnsn else [])
        io_named.append(("lns_a", 1 + 2 * len(r.core_list) + 5 + len(w40_args) + len(io_rt_extra) + len(w40_tail)))
        lns_tail += [(p.y << 6) | p.x for c_ in s_cores + (pick(NSR) if lnsn else []) for p in (noc(c_),)]
    # DL_BTAG (above): bit 1 on the last layer, bit 2 on every layer of a decoder with DL_LNS on attention cores (the
    # same for all its layers: the sender's and the receiver's setting agree)
    btag = 0
    if BTAG and lnp and last is not None:
        btag |= 1
    if BTAG and lnsa and W40_SHARED:
        assert nxt is None or (w40n and lnsn and getattr(nxt, "stats", None) is not None), "DL_BTAG: next layer differs"
        btag |= 2
    assert not S192 or (btag & 2 and lnp), "DL_S192 needs DL_BTAG bit 2 (DL_LNS on attention cores, W40_SHARED)"
    if btag:
        defines.append(("DL_BTAG", str(btag)))
        if BTAG_DELAY and btag & 2:
            defines.append(("DL_BTAG_DELAY", BTAG_DELAY))
    if RVALID and lnsa:
        defines.append(("DL_RVALID", "1"))
    prog = (PROG & 1) | ((PROG & 2) if lns else 0)     # (bit 2 needs DL_LNS: the ring's norms take r from a stats core)
    if TAGW_MODE < 2 or S192:
        prog = 0                                         # (needs DA_TAGW >= 2: the word tag_a + 16 free; not DL_S192)
    if prog:
        defines.append(("DL_PROG", str(prog)))
        named = named + [("pg_vw_rel", (DL["tag_a"] + 16 - DL["dbg"]) & 0xFFFFFFFF)]
    io_rt = [(c, [i] + xy(r) + xy(nr) + [a_noc[i].x, a_noc[i].y, sc.buffer_address(), nsc.buffer_address(),
                                         asc.buffer_address()] + w40_args + io_rt_extra + w40_tail + lns_tail)
             for i, c in enumerate(r.core_list)]
    cfg = lambda f: ttnn.ComputeConfigDescriptor(math_fidelity=f, math_approx_mode=False, fp32_dest_acc_en=True,
                                                 dst_full_sync_en=True)
    dm = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default,
                                           noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
    rin = lambda t: [t.buffer_address() + DL["rin"]] if lns else []
    comp_rt = [(c, [sc.buffer_address() + DL["dbg"]] + ([0] if w40 else []) + rin(sc)) for c in r.core_list]
    hcbs, h_crt, h_iort, k_cores = [], [], [], lc
    if w40:
        # ---- helper cores (the partner ring), with their own tensors: w_qkv tiles 3..5 / w_fc1 tiles 4..7 of every K
        # row (and the bias tiles) are L's second halves
        pr = P.r
        hc = pr.cores
        hcbs = [_alias(GS, psc, DL["ga"], 2560), _alias(OX, psc, DL["ox"], 512),
                tcb(ONE, P.one), tcb(ONES, P.ones), tcb(IDENT, P.ident),
                ttnn.CBDescriptor(total_size=256, core_ranges=hc, format_descriptors=[
                    ttnn.CBFormatDescriptor(R, f32, 128, ttnn.TileDescriptor(1, 32))]),
                _cb(RX, u32, 64, 4 * 64, hc), _cb(TX, u32, 64, 4 * 64, hc),
                tcb(WQKV, P.w["w_qkv"]), tcb(WFC1, P.w["w_fc1"]), _bias_cb(BQKV, P, "qkv_h", P.b_qkv, 6, w0=3), _bias_cb(BFC1, P, "fc1_h", P.b_fc1, 8, w0=4),
                _alias(ST, psc, DL["hst"], 384, dtype=f32, page=128), _alias(SA, psc, DL["sa"], 64),
                _alias(SB, psc, DL["sb"], 64)] + ([_bsel(P)[0]] if bsel else [])
        role = 0x10000 if W40_SHARED else 0
        h_iort = [(c, [i | role] + xy(r) + [psc.buffer_address(), sc.buffer_address(), a_noc[i].x, a_noc[i].y,
                                             asc.buffer_address()]) for i, c in enumerate(pr.core_list)]
        h_crt = [(c, [psc.buffer_address() + DL["hdbg"], 1] + rin(psc)) for c in pr.core_list]
        if W40_SHARED:
            k_cores = ttnn.CoreRangeSet(set(list(lc.ranges()) + list(hc.ranges())))
    if lns and not lnsa:
        # ---- stats cores (K cores of ring SR): the slots in their hst area, the selector tiles, cb_r. Stats core j
        # serves ring cores / helpers j * n .. j * n + n - 1 (n = 20 / K)
        assert W40_SHARED, "DL_LNS needs W40_SHARED=1"
        ssc = SR.sc
        scs = ttnn.CoreRangeSet(set(ttnn.CoreRange(c_, c_) for c_ in s_cores))
        hcbs += [ttnn.CBDescriptor(total_size=256, core_ranges=scs, format_descriptors=[
                     ttnn.CBFormatDescriptor(R, f32, 128, ttnn.TileDescriptor(1, 32))]),
                 _cb(RX, u32, 64, 4 * 64, scs), _cb(TX, u32, 64, 4 * 64, scs),
                 _alias(ST, ssc, DL["hst"], 384, dtype=f32, page=128, cores=scs), _alias(SA, ssc, DL["sa"], 64, cores=scs),
                 _alias(SB, ssc, DL["sb"], 64, cores=scs)]
        n = len(r.core_list) // LNS_K
        h_iort += [(c_, [j | 0x20000, n, ssc.buffer_address(), sc.buffer_address(), psc.buffer_address()]
                    + xy(r)[j * n:(j + 1) * n] + xy(P.r)[j * n:(j + 1) * n]) for j, c_ in enumerate(s_cores)]
        h_crt += [(c_, [ssc.buffer_address() + DL["sdbg"], 2, 0]) for c_ in s_cores]
        k_cores = ttnn.CoreRangeSet(set(list(k_cores.ranges()) + list(scs.ranges())))
    dbg_def = [("DL_DEBUG", "1")] if debug else []
    kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/dl_compute.cpp", core_ranges=k_cores, compile_time_args=[],
                                named_compile_time_args=named,
                                defines=defines + [("FP32_DEST_ACC_EN", "1")] + dbg_def + GELU_DEF + LOFI_DEF + TAGW_CDEF + S192_DEF,
                                runtime_args=comp_rt + (h_crt if W40_SHARED else []), config=cfg(fidelity)),
          ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/dl_io.cpp", core_ranges=k_cores, compile_time_args=io_ct,
                                named_compile_time_args=io_named, defines=defines + dbg_def + FAN_DEF + WOUT_DEF + TAGW_DEF + Q4_DEF + S192_DEF + DL_LATE_DEF,
                                runtime_args=io_rt + (h_iort if W40_SHARED else []), config=dm)]
    if w40 and not W40_SHARED:
        # the separate helper binaries get neither Q4_DEF (DA_M1, DA_Q4, DL_SACK) nor the DL_LNS / DL_RVALID defines:
        # with DA_M1=1 the helper writes message 1 in the old place and the attention core waits for tags that never
        # come. Not maintained.
        assert not (M1 or Q4 or SACK), "W40_SHARED=0 (separate helper binaries) does not support DA_M1 / DA_Q4 / DL_SACK"
        hdef = [d for d in defines if d[0] in ("DL_LNP", "DL_LNP_PFID", "DL_W40", "DL_W40Q", "DL_KV_ONLY", "DL_BSEL")] + \
               [("DL_HELPER", "1")] + dbg_def
        kd += [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/dl_compute.cpp", core_ranges=hc, compile_time_args=[],
                                     named_compile_time_args=named,
                                     defines=hdef + [("FP32_DEST_ACC_EN", "1")] + GELU_DEF + LOFI_DEF,
                                     runtime_args=h_crt, config=cfg(fidelity)),
               ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/dl_io.cpp", core_ranges=hc, compile_time_args=[],
                                     named_compile_time_args=io_named, defines=hdef + FAN_DEF + WOUT_DEF, runtime_args=h_iort,
                                     config=dm)]

    # ---- attention cores: self attention, then cross attention (four score rows per tile)
    c = L.xc
    ac = ar.cores
    (XQ, XP, KT, V, KB, E33, ONES2, OUT, SYNC, K, VC, MROW, AONE, AONES, SP, IN, POS) = (0, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                                                                                    17, 18, 19, 20, 21, 22)
    nf = XA_KEYS // 32
    ng = nf // 4
    nt = L.kcr.shape[-1] // 32
    # DA_IN16 (default 1): the cross attention's in0 views (q views of the scores, p views of p @ V and p @ ones) are
    # read as 16x32 tiles (their first two faces = rows 0-15, which hold every row in use) with the 2,048 B page of the
    # 32x32 layout, so the matmul issues 8 MVMULs per tile product instead of 16 (normal MOP; the row MOP is 32x32
    # only). Bit-identical; 0 = full 32x32 reads, "q" / "p" = only that operand (probes). DA_IN16_RM=1 (probe, off):
    # the row MOP for those 16x32 reads, outside the LLK's documented support (bit-identical in the tests, a bit faster).
    in16 = os.environ.get("DA_IN16", "1")
    q16, p16 = in16 in ("1", "q"), in16 in ("1", "p")
    if q16:
        acbs = [_alias(XQ + i, c["qpad"], 2048 - 32 * i, 2 * 2048, page=2048, tile=(16, 32)) for i in range(4)]
    else:
        acbs = [tcb(XQ + i, c["qpad"], address_offset=2048 - 32 * i, total_size=2 * 2048) for i in range(4)]
    # DA_P4=1 (experiment): the cross-attention
    # probabilities packed as 4x32 tiles (256 B; CB 23) and read back as 1x32 tiles, row i of block k = tile k of view i
    p32 = os.environ.get("DA_P4", "0") in ("0", "")      # ("0" and unset / empty: off)
    if p32 and p16:
        acbs += [_alias(XP + i, c["ps"], 32 * i, ng * 2048, page=2048, tile=(16, 32)) for i in range(4)]
    elif p32:
        acbs += [tcb(XP + i, c["ps"], address_offset=32 * i, total_size=ng * 2048) for i in range(4)]
    else:
        acbs += [_alias(XP + i, c["ps"], 64 * i, ng * 256, page=256, tile=(1, 32)) for i in range(4)]
        acbs += [_alias(23, c["ps"], 0, ng * 256, page=256, tile=(4, 32))]
    acbs += [tcb(KT, L.kt), tcb(V, L.vt), tcb(KB, c["kb"]), tcb(E33, c["e33"]), tcb(ONES2, c["ones2"]),
             _cb(OUT, bf16, 2048, 2 * 2048, ac), _cb(SYNC, u32, 64, 64, ac),
             tcb(K, L.kcr), tcb(VC, L.vcr), tcb(MROW, c["mrow"]), tcb(AONE, c["one"]), tcb(AONES, c["ones"]),
             _cb(SP, bf16, 2048, nt * 2048, ac), tcb(IN, c["qpad"], address_offset=2048, total_size=2 * 2048),
             _cb(POS, u32, 64, 64, ac)]
    anamed = [("cb_q", XQ), ("cb_p", XP), ("cb_kt", KT), ("cb_v", V), ("cb_kb", KB), ("cb_e33", E33), ("cb_ones2", ONES2),
              ("cb_out", OUT), ("cb_sync", SYNC), ("n_key_tiles", nf), ("chunk", XA4_CHUNK),
              ("cb_k", K), ("cb_vc", VC), ("cb_mrow", MROW), ("cb_one", AONE), ("cb_ones", AONES), ("cb_sp", SP),
              ("cb_in", IN), ("cb_pos", POS), ("n_tiles", nt)]
    aio_named = [("cb_out", OUT), ("cb_sync", SYNC), ("cb_pos", POS), ("n_tiles", nt)] + \
                [(f"off_{k}", v) for k, v in DL.items()] + [(f"aoff_{k}", v) for k, v in DA.items()]
    aio_rt = [(c_, [i] + xy(r) + [sc.buffer_address(), asc.buffer_address(), c["qpad"].buffer_address(),
                                    L.kcr.buffer_address(), L.vcr.buffer_address(), c["mrow"].buffer_address(),
                                    pos.buffer_address()]) for i, c_ in enumerate(ar.core_list)]
    a_def, a_crt = [], [[] for _ in ar.core_list]
    if lnsa:
        # DL_LNS: attention core j * n (j < K) is a stats core for ring cores / helpers j * n .. j * n + n - 1. Runtime
        # args behind the others: n (0: not a stats core), its slot area, the helpers' scratch area, their coordinates
        LST, LSA, LSB, LR, LX = 24, 25, 26, 27, 28
        n = len(r.core_list) // LNS_K
        acbs += [_alias(LST, asc, DA["lst"] + 384 * L.lidx, 384, dtype=f32, page=128), _alias(LSA, asc, DA["sa"], 64),
                 _alias(LSB, asc, DA["sb"], 64),
                 ttnn.CBDescriptor(total_size=256, core_ranges=ac, format_descriptors=[
                     ttnn.CBFormatDescriptor(LR, f32, 128, ttnn.TileDescriptor(1, 32))]),
                 _cb(LX, u32, 64, 4 * 64, ac)]
        anamed += [("cb_st", LST), ("cb_sa", LSA), ("cb_sb", LSB), ("cb_r", LR), ("cb_lx", LX),
                   ("ln_inv_n", bits(1.0 / 1280)), ("ln_eps", bits(1e-5))]
        aio_named += [("cb_r", LR), ("cb_lx", LX)]
        a_def = [("DA_LNS", str(LNS_K))] + ([("DL_RVALID", "1")] if RVALID else [])
        for i, c_ in enumerate(ar.core_list):
            st = i % n == 0
            aio_rt[i][1].extend([n if st else 0, lst(L), psc.buffer_address()] + (xy(P.r)[i:i + n] if st else []))
            a_crt[i] = [1 if st else 0]
    kd += [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/da_compute.cpp", core_ranges=ac, compile_time_args=[],
                                 named_compile_time_args=anamed,
                                 defines=([("DL_DEBUG", "1")] if debug else []) + ([] if p32 else [("DA_P4", "1")]) +
                                         ([("DA_Q16", "1")] if q16 else []) + ([("DA_P16", "1")] if p16 and p32 else []) +
                                         ([("DA_IN16_RM", "1")] if os.environ.get("DA_IN16_RM") == "1" else []) +
                                         ([("DA_KV_ONLY", "1")] if kv_only else []) + ([("DA_W40Q", "1")] if qkvh else []) + a_def,
                                 runtime_args=[(c_, [asc.buffer_address() + DA["dbg"]] + a_crt[i]) for i, c_ in enumerate(ar.core_list)],
                                 config=cfg(at_fidelity)),
           ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/da_io.cpp", core_ranges=ac,
                                 compile_time_args=list(ttnn.TensorAccessorArgs(pos).get_compile_time_args()),
                                 named_compile_time_args=aio_named + [("out_tile", 2048), ("out_face", 512)],
                                 defines=([("DL_DEBUG", "1")] if debug else []) + FAN_DEF + WOUT_DEF + ([("DA_KV_ONLY", "1")] if kv_only else [])
                                         + ([("DA_W40Q", "1")] if qkvh else []) + a_def + TAGW_DEF + Q4_DEF + LATE_DEF,
                                 runtime_args=aio_rt, config=dm)]
    # DL_CFG_PAD="<layer>:<bytes>,..." (default "1:1024", with LAUNCH_FIX=0 "0" = off): that many bytes of common runtime arguments
    # that no kernel reads, on the compute kernel of that layer's program; they only enlarge the program's non-binary
    # kernel config. tt-metal places every program's config (runtime args, CB configs, then all its binaries) in a
    # 70,704-byte ring in each core's L1, laid out per trace from scratch (SimpleTraceAllocator: top-down for data used
    # once, an overwrite of a region of the program just before = the dispatcher waits for that program to finish
    # before it writes the binaries). The layer programs need 30-34 KB each, so the ring holds two. Without the pad,
    # layer 3's binaries find no hole that misses layer 2's runtime arguments (left in the gap below layer 1): +3.1 us
    # per one-step trace. With layer 1's config about 1 KB larger, layer 3 lands on finished programs' regions, and the
    # two-step trace of the loop (sram_whisper.py TRACE_STEPS=2) stays free of such waits too. The window depends on
    # the binaries' sizes and has to be measured again whenever the layer kernels change (gapx.py <lang> ... 1 2 with
    # DL_CFG_PAD=0 / 1:512 / ...: us per token of the one-step trace k1 and the two-step trace k2). With the kernels
    # of DL_LNS (2026-12-13, ja; en the same at 0 / 1024 / 1664):
    #   pad      0     512    768    1024   1280   1472   1664   2304   3072
    #   k1     160.4  160.0  157.4  157.5  157.5  157.1  157.3  157.4  157.1     (free of the wait from 768 on)
    #   k2     153.7  153.3  153.7  153.7  153.7  156.1  156.5  156.6  158.2     (free of waits up to 1280)
    # so 768 .. 1280, default 1024. (Before DL_LNS the window was about 1.0 .. 2.3 KB and the default 1664.) Outside
    # the window nothing but the time changes (about 3 us per token).
    # With DL_BTAG (2026-12-13, ja, us per token k1 / k2): pad 0 156.0 / 149.3, 512 153.0 / 149.3, 640 152.9 / 149.4,
    # 768 153.1 / 149.4, 896 152.8 / 149.3, 1024 153.0 / 149.4, 1152 153.0 / 152.2, 1280 152.8 / 151.9, 1472 153.0 / 151.8:
    # window 512 .. 1024, default 768 (inside the window without DL_BTAG too).
    # With the audit's message forms (DA_TAGW=4 DA_Q4 DA_M1, the default) and DL_BIAS5 / VP_ROLE=2 (2026-12-13, k1 / k2;
    # ja: pad 0 155.8 / 149.4, 512 152.8 / 149.3, 640 152.9 / 149.3, 768 153.0 / 149.3, 1024 152.8 / 152.1; en: 0 189.8 /
    # 183.3, 512 186.8 / 183.3, 640 186.8 / 183.3, 768 186.8 / 183.2, 1024 186.8 / 186.1): window 512 .. 768, default 640.
    # With the previous forms (DA_TAGW=1 DA_Q4=0 DA_M1=0 VP_REC=0): ja 512 149.5 / 145.9, 768 149.9 / 146.3, 1024 149.6 /
    # 145.9; en 512 183.8 / 180.3, 768 183.6 / 180.0, 1024 183.5 / 182.8 - 640 is inside that window too.
    pads = os.environ.get("DL_CFG_PAD", ("1:640" if BTAG else "1:1024") if os.environ.get("LAUNCH_FIX", "1") != "0" else "0")
    for it in filter(None, pads.split(",") if pads != "0" else []):
        li, nb = map(int, it.split(":"))
        if li == r.core_list[0].y // 2 and not kv_only:
            kd[0].common_runtime_args = [0] * (nb // 4)
    return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs + hcbs + acbs)
