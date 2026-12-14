"""Encoder fc1 as our own program: GELU(x @ W + b) with the GELU hidden behind the matmul.

tt-metal's fc1 (2D multicast matmul, fused bias + tanh GELU) runs the whole matmul first and then bias + GELU over the
80 output tiles of a core: 182 us, of which 88 us are the GELU alone on the SFPU. Here every core holds the whole inner
dimension of its rows, so an output sub-block is finished in one go (32-bit accumulation in DEST, nothing spills), and
its GELU runs on the pack thread while the math thread is in the next sub-block (kernels/efc1_compute.cpp,
kernels/efc1_io.cpp; compute alone: fc1_probe.py).

    k = Fc1K(dev)
    wg = k.pack(w8, bias_row)           # once per layer: weights laid out per (core column, 4 output columns) in DRAM
    k.begin()                           # once per encoder run: a 3 KB state tensor on every core (tags, a ones tile)
    y = k(x, wg)                        # x [1,1,1500,1280] block-sharded 10 x 10 (5 x 4 tiles) -> y [.., 5120], same grid
    k.end()

swap=True (kernels: EF_SWAP): the operands change sides, y^T = W^T @ x^T, so that the 8-bit weights are the operand the
multiplier reads 7 bits of and HiFi2 loses nothing (as x @ W it drops the last bit of every activation, which HiFi3
repairs with a third pass). The weights are stored transposed (rounded to 8 bits in that orientation), x is
transposed by the unpacker, the output tiles in DEST before they are packed:
    wg = k.pack_swap(w, bias_row)       # w: torch [1280, 5120]

fid=LoFi (without swap): ONE multiplier pass, x @ W. The pass reads all of x and the 5 most significant bits of a
weight, so the caller rounds the weights to 5 significant bits beforehand (enc_qkv.round_bits; nothing is cut then),
and the bias is stored as three 5-bit terms (rows 0..2 of its tile; cb_one has ones in columns 0..2):
    wg = k.pack(w8, bias_row)           # w8 from the rounded weights
The matmul then takes 42 us instead of 83, and the GELU (85 us of the SFPU) is what bounds the program.

Nothing stays in L1 between encoder runs: the decoder's arena returns to the top of L1, and tt-metal's conv front end
needs 1.1 MB of circular buffers per core from the bottom (a resident tensor below the arena collides with them).
"""
import os
import torch
import ttnn
import sram_decoder as S

HERE = os.path.dirname(os.path.abspath(__file__))
BF16, BFP8, U32, TILE, RM = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.uint32, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

NX, XW, M_MAX, CT, NG = 10, 4, 5, 4, 4        # cores per row, inner tiles per shard, tile rows per shard, columns per slot, slots
KT, NT = NX * XW, NX * CT * NG                # 40 inner tiles, 160 output tile columns
XS = M_MAX * XW * 2048                        # one x slot: 40,960 B
SLOT_TILES = 168                              # weight slot in 8-bit tiles: 160 weights + 4 bias tiles (8,192 B) + 512 B
SLOT = SLOT_TILES * 1088                      # 182,784 B, a multiple of 64
BIAS_OFF = KT * CT * 1088
NY = 10                                       # core rows
PIECE = 286 * 64                              # a core's share of a weight slot (the last core takes the rest)
# the tag tensor (bytes): x tags, weight tags (16 B apart), the word tags are copied from, done, sem, debug words
T_W, T_ONE = NX * 16, NX * 16 + NG * NY * 16
T_DONE, T_SEM, T_DBG, TG_WORDS = T_ONE + 16, T_ONE + 32, T_ONE + 64, 256
T_XRDY = T_DBG + 128                          # two lanes: "this core's x is packed" (processor 0 -> processor 1, efn2_dm.cpp)
assert T_XRDY + 16 <= TG_WORDS * 4
# (T_SEM: two words 16 B apart on the lane heads, "the other cores of the column are past group 0 / group 1")


def _alias(cb, tensor, off, nbytes, dtype, page):
    d = ttnn.cb_descriptor_from_sharded_tensor(cb, tensor, address_offset=off, total_size=nbytes)
    d.format_descriptors = [ttnn.CBFormatDescriptor(cb, dtype, page, ttnn.TileDescriptor(32, 32))]
    return d


def _cb(index, dtype, page, total, cores):
    return ttnn.CBDescriptor(total_size=total, core_ranges=cores,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])


def wloc(locs):
    """the kernels' code of the slots of the weight groups: nibble g = 0 (the slot that outlives the programs) or
    i (slot i - 1 of the scratch)"""
    return sum(l << (4 * g) for g, l in enumerate(locs))


def n_ack(locs):
    """groups whose end the data movement has to hear of: the last group before a later one in the same slot"""
    return max([h + 1 for g, l in enumerate(locs) for h in range(g) if locs[h] == l], default=0)


class Pre:
    """A weight slot per core that outlives the programs, and the word behind it that says what it holds.
    The first weight group of a matmul program arrives 13 - 15 us after its start (its x first, then 100 DRAM
    reads, then the column), and 5 us of that only because row multicasts and the reads' data do not share the NoC
    well (esd_test.py). So that group is fetched into this slot while an earlier program has the NoC to spare:
    fc1's during the attention program (kernels/epf_dm.cpp), the next layer's Q/K/V's behind fc1's own weights
    (kernels/efn2_dm.cpp). The program finds its weight tensor's id in the word and starts with x alone on the NoC;
    without it (first layer, a program run on its own) it fetches the group itself, into the same slot."""

    def __init__(self, dev):
        self.dev, self.t = dev, None
        self.r = S.Ring(dev, NX, NY, 0, 0)
        self.words = (SLOT + 64) // 4       # the slot, then the word that says what it holds (SLOT), the word the
                                            # tags of a fetch ahead are copied from (SLOT + 16, written by the fetch)
        self.spec = ttnn.TensorSpec([1, self.r.n, 1, self.words], U32, RM, self.r.hs(self.words, 1))

    def begin(self):
        if self.t is not None:
            return
        self.t = ttnn.allocate_tensor_on_device(self.spec, self.dev)
        assert self.t.buffer_address() % 64 == 0, self.t.buffer_address()
        kd = [ttnn.KernelDescriptor(
            kernel_source=f"{HERE}/kernels/pre_init.cpp", core_ranges=self.r.cores, compile_time_args=[], named_compile_time_args=[],
            runtime_args=[(c, [self.t.buffer_address() + SLOT]) for c in self.r.core_list], config=DM())]
        ttnn.generic_op([self.t, self.t], ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[]))

    def end(self):
        if self.t is not None:
            ttnn.deallocate(self.t)
            self.t = None

    @property
    def addr(self):
        return self.t.buffer_address()

    @staticmethod
    def wid(wg):
        """what the word holds when group 0 of the weights wg is in the slot; also the value of the tags of a fetch of
        that group ahead (their generation, kernels/enc_lane.h: Prefetch), so never 0 (nothing) or 1 (a tag of the
        program's own fetch)"""
        w = (wg.buffer_address() + 1) & 0xFFFFFFFF
        assert w not in (0, 1), wg.buffer_address()
        return w

    def owners(self):
        """the word of every core (debugging)"""
        return (ttnn.to_torch(self.t).to(torch.int64).reshape(self.r.n, self.words)[:, SLOT // 4] & 0xFFFFFFFF).tolist()


def delay_defs(kernel, proc):
    """test only: ENC_DELAY=epf|eqs|efn delays processor 0 of core ENC_DELAY_CORE ("x,y", logical; default 3,5) by
    ENC_DELAY_US microseconds at the start of that kernel (kernels/enc_lane.h: start_delay)"""
    if proc != 0 or os.environ.get("ENC_DELAY") != kernel:
        return []
    x, y = os.environ.get("ENC_DELAY_CORE", "3,5").split(",")
    return [("LANE_DELAY_TICKS", str(int(float(os.environ.get("ENC_DELAY_US", "200")) * 1350))), ("LANE_DELAY_X", x), ("LANE_DELAY_Y", y)]


def early_defs(kernel="dm", proc=0):
    """ENC_EARLY=1 (default; ENC_EARLY_N = n, default 6): the streaming products of Q/K/V and fc1 start tile row 0 of their
    first weight group when the x slots 0 .. n - 1 are here, before the rest of x (kernels/eqs2_dm.cpp, efn2_dm.cpp:
    two tokens for group 0; eqs_compute.cpp, efn_compute.cpp: the wait for the second before slot n). Same operations
    in the same order. ENC_EARLY=0: no define, the binaries as before. Given to the compute kernel and processor 0 only.
    Debug builds: EQ_DBG_A / EQ_DBG_B = the prefixes of x slots whose arrival is stamped (default 6, 8)."""
    d = []
    if kernel == "dm":                                       # (callers pass "dm" for debug builds only)
        d += [(k, os.environ[k]) for k in ("EQ_DBG_A", "EQ_DBG_B") if os.environ.get(k)]
    if proc != 0 or os.environ.get("ENC_EARLY", "1") != "1":
        return d
    n = int(os.environ.get("ENC_EARLY_N", "6"))
    assert 1 <= n < NX, n
    return d + [("ENC_EARLY", str(n))]


def prefetch_kernels(pre, wg, tg2, t_w2, t_one2, noc, r, extra_defs=(), role=None, extra_named=()):
    """the two data movement kernels that fetch group 0 of wg into pre (kernels/epf_dm.cpp); tg2, t_w2, t_one2: the
    state tensor of the program that will use it, its weight tags and the word they are copied from (t_one2: no
    longer used, the tags carry the weights' id; it is copied from the word pre.addr + SLOT + 16)"""
    assert tg2 % 16 == 0 and t_w2 % 16 == 0 and pre.addr % 16 == 0, (tg2, t_w2, pre.addr)   # (same address modulo 16)
    px = sorted({p.x for p in noc.values()})
    py = sorted({p.y for p in noc.values()})
    rt = [[], []]
    for c in r.core_list:
        p = noc[(c.x, c.y)]
        cols = ([p.x, py[0], p.x, py[-1]], [p.x, py[-1], p.x, py[0]])
        for i in range(2):
            rt[i].append((c, [c.x, c.y] + cols[i] + [pre.addr, Pre.wid(wg), wg.buffer_address(), tg2]
                          + (role[(c.x, c.y)] if role is not None and i == 0 else [])))   # (ENC_E7: enc_sdpa.py)
    return [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/epf_dm.cpp", core_ranges=r.cores,
                                  compile_time_args=list(ttnn.TensorAccessorArgs(wg).get_compile_time_args()),
                                  named_compile_time_args=[("nx", NX), ("ny", NY), ("slot", SLOT), ("piece", PIECE), ("t_w", t_w2),
                                                           ("t_one", t_one2)] + list(extra_named),
                                  defines=[("PROC", str(i)), ("LANE_LINK", os.environ.get("LANE_LINK", "true"))] + list(extra_defs)
                                  + delay_defs("epf", i) + wout_defs(),
                                  runtime_args=rt[i], config=(DM, DM1)[i]()) for i in range(2)]


# ENC_WOUT=1 (default): a weight slot that a processor multicast a piece from is read into again only when the NIU has
# read that piece out of L1 (the outgoing counter of the slot's transaction id; kernels/noc_out.h, enc_lane.h). The NoC
# documentation does not tie the compute kernel's progress, the only gate before, to the NIU's reads of the source.
# ENC_WOUT=0: as before (no define: the same binaries).
WOUT = os.environ.get("ENC_WOUT", "1") == "1"


def wout_defs():
    """define of the kernels that multicast weight pieces and read into the same slots again (efn2_dm, eqs2_dm, epf_dm
    through enc_lane.h; efc1_w, efn_w)"""
    return [("ENC_WOUT", "1")] if WOUT else []


RLEAD = os.environ.get("EF_RLEAD", "0")         # weight kernels: DRAM reads in the order of the column's sends (0: all at once)
LANES = os.environ.get("ENC_LANES", "1") == "1" # x and weights on two lanes, one per NoC (kernels/enc_lane.h, efn2_dm.cpp, eqs2_dm.cpp)
DM = lambda: ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default,
                                               noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
DM1 = lambda: ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default,
                                                noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)


class Fc1K:
    def __init__(self, dev, rows=1500, d=1280, fast_gelu=True, gelu=True, debug=False, chain=1, wchain=1, ns=2, r7=False,
                 fid=ttnn.MathFidelity.HiFi2, swap=False, swap_loop=False, xdelay=0):
        """ns: weight slots per core (2..4). 4 = every group has its own (1.14 MB of scratch per core, more than the
        encoder has left next to the decoder's resident data); 2 = slots are refilled behind the compute (0.78 MB)."""
        assert d == KT * 32 and 2 <= ns <= NG
        self.dev, self.fast, self.gelu, self.debug, self.chain, self.wchain, self.ns = dev, fast_gelu, gelu, debug, chain, wchain, ns
        # our own GELU routine instead of tt-metal's tanh form: "p8" (kernels/gelu_p8.h) or "r7" / True (kernels/gelu_r7i.h)
        self.gk = "r7" if r7 is True else (r7 or "")
        assert self.gk in ("", "r7", "p8")
        self.gdef = [(f"EF_GELU_{self.gk.upper()}", "1")] if self.gk else []
        self.fid, self.swap, self.swap_loop, self.last_q = fid, swap, swap_loop, None
        self.xdelay = xdelay                                    # experiment: every core holds its x back for so many ticks
        self.lanes = None                                       # fused(): None = LANES (the environment), True / False
        self.nb = 3 if fid == ttnn.MathFidelity.LoFi else 1     # terms of the bias (one pass reads 5 bits of each)
        assert not (swap and self.nb > 1), "one pass: x @ W (the swapped product would cut x to 5 bits)"
        self.scr = NX * XS + ns * SLOT + 64                     # per core: x slots, weight slots, room to align to 64 B
        self.r = r = S.Ring(dev, NX, 10, 0, 0)
        mt = -(-rows // 32)
        assert -(-mt // 10) == M_MAX
        self.m_rows = [max(0, min(M_MAX, mt - M_MAX * cy)) for cy in range(10)]
        self.noc = {(c.x, c.y): dev.worker_core_from_logical_core(c) for c in r.core_list}
        grid = ttnn.CoreGrid(y=10, x=NX)
        self.mc_out = ttnn.create_sharded_memory_config((M_MAX * 32, CT * NG * 32), core_grid=grid, strategy=ttnn.ShardStrategy.BLOCK,
                                                        orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                                        use_height_and_width_as_shard_shape=True)
        self.tg = None                                          # state tensor: begin() .. end()
        self.tg_spec = ttnn.TensorSpec([1, r.n, 1, TG_WORDS + 512], U32, RM, r.hs(TG_WORDS + 512, 1))
        self.scr_spec = ttnn.TensorSpec([1, r.n, 1, self.scr // 4], U32, RM, r.hs(self.scr // 4, 1))
        scr_pre = self.scr - SLOT                               # with group 0 in the slot that outlives the programs (Pre)
        self.scr_spec_pre = ttnn.TensorSpec([1, r.n, 1, scr_pre // 4], U32, RM, r.hs(scr_pre // 4, 1))
        self.wg_spec = ttnn.TensorSpec([1, 1, NG * NY * NX, PIECE // 4], U32, RM, ttnn.DRAM_MEMORY_CONFIG)
        self.c0 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})

    # ---- once per encoder run
    def begin(self):
        if self.tg is not None:
            return
        self.tg = ttnn.allocate_tensor_on_device(self.tg_spec, self.dev)
        src, last = ("eq_init", ("ncol", self.nb)) if self.nb > 1 else ("efc1_init", ("swap", int(self.swap)))
        kd = [ttnn.KernelDescriptor(
            kernel_source=f"{HERE}/kernels/{src}.cpp", core_ranges=self.r.cores, compile_time_args=[],
            named_compile_time_args=[("tg_bytes", TG_WORDS * 4), ("t_one", T_ONE), last],
            runtime_args=[(c, [self.tg.buffer_address()]) for c in self.r.core_list], config=DM())]
        ttnn.generic_op([self.tg, self.tg], ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[]))   # (needs >= 2 tensors)

    def end(self):
        if self.tg is not None:
            ttnn.deallocate(self.tg)
            self.tg = None

    # ---- once per layer
    def pack(self, w8, bias):
        """w8: [.., 1280, 5120] 8-bit tiles on the device; bias: torch [5120]. Returns the DRAM tensor of the 40 slots,
        each as 10 pieces (one page per reading core)."""
        dev = self.dev
        b = torch.zeros(1, 1, 32, NT * 32)
        rest = bias.double().reshape(-1)
        for i in range(self.nb):                                # (the last term takes what bfloat16 holds of the rest)
            if i < self.nb - 1:
                m, e = torch.frexp(rest)
                b[0, 0, i] = torch.ldexp(torch.trunc(m * 32) / 32, e).float()
            else:
                b[0, 0, i] = rest.float()
            rest = rest - b[0, 0, i].double()
        bt = ttnn.from_torch(b, dtype=BF16, layout=TILE, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        wg = ttnn.allocate_tensor_on_device(self.wg_spec, dev)
        ct = []
        for t in (w8, bt, wg):
            ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        kd = [ttnn.KernelDescriptor(
            kernel_source=f"{HERE}/kernels/efc1_pack.cpp", core_ranges=self.c0, compile_time_args=ct,
            named_compile_time_args=[("cb_buf", 0), ("slot", SLOT), ("kt", KT), ("nt", NT), ("ct", CT), ("w_tile", 1088), ("b_tile", 2048),
                                     ("piece", PIECE), ("ny", NY), ("ng", NG)],
            runtime_args=[(ttnn.CoreCoord(0, 0), [w8.buffer_address(), bt.buffer_address(), wg.buffer_address()])], config=DM())]
        ttnn.generic_op([w8, bt, wg], ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[_cb(0, U32, SLOT, SLOT, self.c0)]))
        ttnn.synchronize_device(dev)
        ttnn.deallocate(bt)
        return wg

    def pack_swap(self, w, bias, keep=False):
        """w: torch [1280, 5120] (rows = inputs), bias: torch [5120]. W^T is rounded to 8 bits on the host (16 inputs of
        one output share an exponent) and laid out as in efc1_pack.cpp (EF_SWAP); the bias gets two 7-bit terms, in
        columns 0 and 16 of its tile (separate exponents). keep: self.last_q = the stored (weights [1280, 5120], bias)."""
        dev = self.dev
        assert tuple(w.shape) == (KT * 32, NT * 32), w.shape
        host8 = lambda t: ttnn.from_torch(t, dtype=BFP8, layout=TILE)
        wt = host8(w.float().t().contiguous().reshape(1, 1, NT * 32, KT * 32))
        b = bias.double().reshape(-1)
        bt = torch.zeros(1, 1, NT * 32, 32)
        bt[0, 0, :, 0] = b.float()
        hi = ttnn.to_torch(host8(bt)).double()[0, 0, :, 0]
        bt[0, 0, :, 0], bt[0, 0, :, 16] = hi.float(), (b - hi).float()
        bt = host8(bt)
        if keep:
            bq = ttnn.to_torch(bt).double()[0, 0]
            self.last_q = (ttnn.to_torch(wt).double()[0, 0].t().contiguous(), bq[:, 0] + bq[:, 16])
        wt, bt = (ttnn.to_device(t, dev, memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in (wt, bt))
        wg = ttnn.allocate_tensor_on_device(self.wg_spec, dev)
        ct = []
        for t in (wt, bt, wg):
            ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        kd = [ttnn.KernelDescriptor(
            kernel_source=f"{HERE}/kernels/efc1_pack.cpp", core_ranges=self.c0, compile_time_args=ct, defines=[("EF_SWAP", "1")],
            named_compile_time_args=[("cb_buf", 0), ("slot", SLOT), ("kt", KT), ("nt", NT), ("ct", CT), ("w_tile", 1088), ("b_tile", 1088),
                                     ("piece", PIECE), ("ny", NY), ("ng", NG)],
            runtime_args=[(ttnn.CoreCoord(0, 0), [wt.buffer_address(), bt.buffer_address(), wg.buffer_address()])], config=DM())]
        ttnn.generic_op([wt, bt, wg], ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[_cb(0, U32, SLOT, SLOT, self.c0)]))
        ttnn.synchronize_device(dev)
        ttnn.deallocate(wt)
        ttnn.deallocate(bt)
        return wg

    # ---- per call
    def program(self, x, y, scr, wg):
        r, lc = self.r, self.r.cores
        pad = (-scr.buffer_address()) % 64
        base = scr.buffer_address() + pad
        tg = self.tg.buffer_address()
        assert x.buffer_address() % 16 == 0 and tg % 16 == 0, (x.buffer_address(), tg)
        XG, W, OUT, ONE, RX, B0 = 0, 1, 2, 3, 4, 5
        tcb = ttnn.cb_descriptor_from_sharded_tensor
        ns = self.ns
        cbs = [_alias(XG, scr, pad, NX * XS, BF16, 2048), _alias(W, scr, pad + NX * XS, ns * SLOT, BFP8, 1088), tcb(OUT, y),
               _alias(ONE, self.tg, TG_WORDS * 4, 2048, BF16, 2048), _cb(RX, U32, 64, 4 * 64, lc)]
        if not self.swap:
            cbs += [_alias(B0 + g, scr, pad + NX * XS + g * SLOT + BIAS_OFF, CT * 2048, BF16, 2048) for g in range(ns)]
        px = sorted({p.x for p in self.noc.values()})
        py = sorted({p.y for p in self.noc.values()})
        io_rt, w_rt = [], []
        for c in r.core_list:
            p = self.noc[(c.x, c.y)]
            top = self.noc[(c.x, 0)]
            io_rt.append((c, [c.x, c.y, px[0], p.y, px[-1], p.y, NX, x.buffer_address(), base, tg, top.x, top.y]))
            # NoC 1: the rectangle from its far corner
            w_rt.append((c, [c.y, p.x, py[-1], p.x, py[0], NY, base + NX * XS, tg, c.y * NX + c.x, wg.buffer_address()]))
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, math_approx_mode=False, fp32_dest_acc_en=True,
                                           dst_full_sync_en=False)
        named = [("cb_xg", XG), ("cb_w", W), ("cb_b0", B0), ("cb_one", ONE), ("cb_out", OUT), ("cb_rx", RX), ("m_max", M_MAX),
                 ("xw", XW), ("nx", NX), ("ct", CT), ("ng", NG), ("ns", ns), ("slot_tiles", SLOT_TILES), ("fast", int(self.fast))]
        io_named = [("cb_rx", RX), ("xs", XS), ("slot", SLOT), ("piece", PIECE), ("nx", NX), ("ny", NY), ("ng", NG), ("ns", ns),
                    ("t_w", T_W), ("t_one", T_ONE), ("t_done", T_DONE), ("t_sem", T_SEM), ("t_dbg", T_DBG),
                    ("xdelay", self.xdelay)]
        io_def = [("EF_CHAIN", str(self.chain))] + ([("EF_DEBUG", "1")] if self.debug else [])
        kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/efc1_compute.cpp", core_ranges=lc, compile_time_args=[],
                                    named_compile_time_args=named,
                                    defines=([] if self.gelu else [("EF_NO_GELU", "1")]) + ([("EF_SWAP", "1")] if self.swap else [])
                                    + self.gdef
                                    + ([("EF_SWAP_LOOP", "1")] if self.swap_loop else []),
                                    runtime_args=[(c, [self.m_rows[c.y], tg + T_DONE]) for c in r.core_list], config=cfg),
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/efc1_io.cpp", core_ranges=lc, compile_time_args=[],
                                    named_compile_time_args=io_named, defines=io_def, runtime_args=io_rt, config=DM()),
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/efc1_w.cpp", core_ranges=lc,
                                    compile_time_args=list(ttnn.TensorAccessorArgs(wg).get_compile_time_args()),
                                    named_compile_time_args=io_named,
                                    defines=[("EF_WCHAIN", str(self.wchain)), ("EF_RLEAD", RLEAD)] + ([("EF_DEBUG", "1")] if self.debug else [])
                                    + wout_defs(),
                                    runtime_args=w_rt, config=DM1())]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)

    # ---- per call, with the addition and the norm in front (enc_addnorm.AddNorm) in the same launch
    def program_an(self, A, h, o, h1, y, scr, wg, pre=None, nxt=None):
        """kernels/efn_compute.cpp, efn_io.cpp, efn_w.cpp: the two programs' kernels joined. A: an AddNorm after begin().
        pre: a Pre after begin(): the first weight group lives there (and has been fetched ahead, if its word says so);
        nxt = (weights, state tensor address, offset of its weight tags): group 0 of those weights is fetched into pre
        when this program's own group 0 is done with."""
        import enc_addnorm as EA
        assert (self.swap or self.nb > 1) and self.gelu and not self.swap_loop and A.halves and A.split == "near"
        r, lc = self.r, self.r.cores
        pad = (-scr.buffer_address()) % 64
        base = scr.buffer_address() + pad
        tg, st = self.tg.buffer_address(), A.st.buffer_address()
        assert tg % 16 == 0 and st % 16 == 0 and base % 64 == 0, (tg, st, base)
        XG, W, OUT, ONE, RX = 0, 1, 2, 3, 4
        H, O, H1, I, SEL, GM, OWN, SL, T, TV, RC, HS, RXE, TXE = range(8, 22)
        WP, B0 = 5, 22                                          # (B0 + slot code: the bias tiles of the weight slots, unswapped)
        tcb = ttnn.cb_descriptor_from_sharded_tensor
        ns = self.ns
        lanes = LANES if self.lanes is None else self.lanes
        assert pre is None or lanes, "the slot that outlives the programs: two lanes only"
        assert nxt is None or pre is not None
        # slots of the groups: without pre, g % ns of the scratch; with it, group 0 there and ns - 1 in the scratch
        locs = [1 + g % ns for g in range(NG)] if pre is None else [0] + [1 + g % (ns - 1) for g in range(NG - 1)]
        nsl = max(locs)
        # T_SEM holds two acknowledgement words (the third would be T_DBG, never cleared): pre with ns = 2 gives
        # locs [0, 1, 1, 1] = three; fast12 has ns = 3 -> [0, 1, 2, 1] = two
        assert n_ack(locs) <= 2, f"slot plan {locs} needs {n_ack(locs)} acknowledgement words, the kernels have 2 (pre needs ns >= 3)"
        F32 = ttnn.float32
        al = lambda cb, off, n, dtype, page: _alias(cb, A.st, off, n, dtype, page)
        cbs = [_alias(XG, scr, pad, NX * XS, BF16, 2048), _alias(W, scr, pad + NX * XS, nsl * SLOT, BFP8, 1088), tcb(OUT, y),
               _alias(ONE, self.tg, TG_WORDS * 4, 2048, BF16, 2048), _cb(RX, U32, 64, 4 * 64, lc),
               tcb(H, h), tcb(O, o), tcb(H1, h1),
               al(I, EA.O_I, 2048, BF16, 2048), al(SEL, EA.O_SEL, M_MAX * 2048, BF16, 2048),
               al(GM, EA.O_GM, M_MAX * 4096, F32, 4096), al(OWN, EA.O_OWN, 4096, F32, 4096),
               al(SL, EA.O_SL, 12 * EA.SLOT, F32, EA.SLOT), al(T, EA.O_T, 4096, F32, 4096),
               al(TV, EA.O_T, 4352, F32, 64), al(RC, EA.O_RC, M_MAX * 4096, F32, 4096),
               _cb(HS, U32, 64, 4 * 64, lc), _cb(RXE, U32, 64, 4 * 64, lc), _cb(TXE, U32, 64, 4 * 64, lc)]
        if pre is not None:
            cbs.append(_alias(WP, pre.t, 0, SLOT, BFP8, 1088))
        if not self.swap:
            cbs += [_alias(B0 + 1 + g, scr, pad + NX * XS + g * SLOT + BIAS_OFF, CT * 2048, BF16, 2048) for g in range(nsl)]
            if pre is not None:
                cbs.append(_alias(B0, pre.t, BIAS_OFF, CT * 2048, BF16, 2048))
        wl_named = [("wloc", wloc(locs)), ("n_ack", n_ack(locs) if nxt is None else max(1, n_ack(locs))), ("cb_wp", WP)]
        px = sorted({p.x for p in self.noc.values()})
        py = sorted({p.y for p in self.noc.values()})
        io_rt, w_rt = [], []
        for c in r.core_list:
            p = self.noc[(c.x, c.y)]
            top = self.noc[(c.x, 0)]
            d0, d1 = A.dests(c)
            io_rt.append((c, [c.x, c.y, px[0], p.y, px[-1], p.y, NX, base, tg, top.x, top.y, st, p.y, len(d0)] + d0))
            w_rt.append((c, [c.y, p.x, py[-1], p.x, py[0], NY, base + NX * XS, tg, c.y * NX + c.x, wg.buffer_address(),
                             c.x, st, p.y, len(d1)] + d1))
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, math_approx_mode=False, fp32_dest_acc_en=True,
                                           dst_full_sync_en=False)
        named = [("cb_xg", XG), ("cb_w", W), ("cb_one", ONE), ("cb_out", OUT), ("cb_rx", RX), ("m_max", M_MAX),
                 ("xw", XW), ("nx", NX), ("ct", CT), ("ng", NG), ("ns", ns), ("slot_tiles", SLOT_TILES), ("fast", int(self.fast)),
                 ("cb_h", H), ("cb_o", O), ("cb_h1", H1), ("cb_i", I), ("cb_sel", SEL), ("cb_gm", GM), ("cb_own", OWN),
                 ("cb_sl", SL), ("cb_t", T), ("cb_tv", TV), ("cb_rc", RC), ("cb_hs", HS), ("cb_rxe", RXE), ("cb_txe", TXE),
                 ("inv_n", EA.bits(EA.Q_GAIN / A.d)), ("eps", EA.bits(A.eps)), ("cb_b0", B0)] + wl_named
        io_named = [("cb_rx", RX), ("xs", XS), ("slot", SLOT), ("piece", PIECE), ("nx", NX), ("ny", NY), ("ng", NG), ("ns", ns),
                    ("t_w", T_W), ("t_one", T_ONE), ("t_done", T_DONE), ("t_sem", T_SEM), ("t_dbg", T_DBG),
                    ("cb_rxe", RXE), ("cb_txe", TXE), ("e_slot", EA.SLOT), ("e_tag", EA.TAG), ("o_own", EA.O_OWN), ("o_sl", EA.O_SL),
                    ("o_go", EA.O_GO), ("o_dbg", EA.O_DBG)]
        dbg = self.debug
        cmp = ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/efn_compute.cpp", core_ranges=lc, compile_time_args=[],
                                    named_compile_time_args=named,
                                    defines=([("EAN_DEBUG", "1")] if dbg else []) + ([] if self.swap else [("EF_NOSWAP", "1")])
                                    + self.gdef + (early_defs("compute") if lanes else []),   # (ENC_EARLY: two lanes only)
                                    runtime_args=[(c, [self.m_rows[c.y], tg + T_DONE, c.x, st + EA.O_DBG]) for c in r.core_list],
                                    config=cfg)
        if lanes:                                               # kernels/efn2_dm.cpp on both processors
            nwg, ntg, nt_w = nxt if nxt is not None else (None, 0, T_W)
            assert ntg % 16 == 0 and nt_w % 16 == 0, (ntg, nt_w)   # (the tags' source word: same address modulo 16)
            tail = [0, 0, 0, 0, 0] if pre is None else [pre.addr, Pre.wid(wg)] + (
                [0, 0, 0] if nwg is None else [nwg.buffer_address(), ntg, Pre.wid(nwg)])
            rt = [[], []]
            for c in r.core_list:
                p, h0, h1 = self.noc[(c.x, c.y)], self.noc[(c.x, 0)], self.noc[(c.x, 1)]
                rects = ([px[0], p.y, px[-1], p.y, p.x, py[0], p.x, py[-1]],        # NoC 0: row, column
                         [px[-1], p.y, px[0], p.y, p.x, py[-1], p.x, py[0]])        # NoC 1: from the far corner
                for i, d in enumerate(A.dests(c)):
                    rt[i].append((c, [c.x, c.y] + rects[i] + [base, tg, c.y * NX + c.x, wg.buffer_address(), h0.x, h0.y, h1.x, h1.y,
                                                              st, p.y] + tail + [len(d)] + d))
            # (two accessors: this program's weights, and the weights whose group 0 is fetched ahead)
            wct = list(ttnn.TensorAccessorArgs(wg).get_compile_time_args()) \
                + list(ttnn.TensorAccessorArgs(wg if nwg is None else nwg).get_compile_time_args())
            dm = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/efn2_dm.cpp", core_ranges=lc, compile_time_args=wct,
                                        named_compile_time_args=io_named + wl_named[:2] + [("t_xrdy", T_XRDY), ("t_w2", nt_w)],
                                        defines=[("PROC", str(i)), ("EFN_RD0", os.environ.get("EFN_RD0", "1")),
                                                 ("LANE_LINK", os.environ.get("LANE_LINK", "true"))]
                                        + ([("EF_DEBUG", "1")] if dbg else []) + delay_defs("efn", i)
                                        + early_defs("dm" if dbg else "", i) + EA.xg_defs(A.noc_y) + wout_defs(),
                                        runtime_args=rt[i], config=(DM, DM1)[i]()) for i in range(2)]
            return ttnn.ProgramDescriptor(kernels=[cmp] + dm, semaphores=[], cbs=cbs)
        kd = [cmp,
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/efn_io.cpp", core_ranges=lc, compile_time_args=[],
                                    named_compile_time_args=io_named,
                                    defines=[("EF_CHAIN", str(self.chain))] + ([("EF_DEBUG", "1")] if dbg else []) + EA.xg_defs(),
                                    runtime_args=io_rt, config=DM()),
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/efn_w.cpp", core_ranges=lc,
                                    compile_time_args=list(ttnn.TensorAccessorArgs(wg).get_compile_time_args()),
                                    named_compile_time_args=io_named,
                                    defines=[("EF_WCHAIN", str(self.wchain)), ("EF_RLEAD", RLEAD)] + ([("EF_DEBUG", "1")] if dbg else [])
                                    + EA.xg_defs() + wout_defs(),
                                    runtime_args=w_rt, config=DM1())]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)

    def fused(self, h, o, wg, A, pre=None, nxt=None):
        """h, o: bfloat16 [1,1,rows,1280], block-sharded as the residual stream. Returns (h + o, fc1 of its norm): what
        A(h, o) followed by self(x, wg) return, bit for bit, without x becoming a tensor. pre, nxt: see program_an."""
        dev = self.dev
        assert len(h.shape) == 4 and len(o.shape) == 4, "4D tensors"
        h1 = ttnn.allocate_tensor_on_device(ttnn.TensorSpec(list(h.shape), BF16, TILE, h.memory_config()), dev)
        y = ttnn.allocate_tensor_on_device(ttnn.TensorSpec(list(h.shape)[:-1] + [NT * 32], BF16, TILE, self.mc_out), dev)
        scr = ttnn.allocate_tensor_on_device(self.scr_spec if pre is None else self.scr_spec_pre, dev)
        ins = [h, o, wg, self.tg, A.st, scr, h1, y] + ([] if pre is None else [pre.t]) + ([] if nxt is None else [nxt[0]])
        ttnn.generic_op(ins, self.program_an(A, h, o, h1, y, scr, wg, pre, nxt))
        ttnn.deallocate(scr)
        return h1, y

    def __call__(self, x, wg):
        dev = self.dev
        y = ttnn.allocate_tensor_on_device(ttnn.TensorSpec(list(x.shape)[:-1] + [NT * 32], BF16, TILE, self.mc_out), dev)
        scr = ttnn.allocate_tensor_on_device(self.scr_spec, dev)
        ttnn.generic_op([x, wg, self.tg, scr, y], self.program(x, y, scr, wg))
        ttnn.deallocate(scr)
        return y

    def ticks(self):
        """debug=True: wall-clock ticks of the data movement kernel of the last call, [cores, 8]."""
        w = ttnn.to_torch(self.tg).to(torch.int64).reshape(self.r.n, TG_WORDS + 512)[:, T_DBG // 4:T_DBG // 4 + 32] & 0xFFFFFFFF
        return w                                                # words 0..15: efc1_io.cpp, 16..31: efc1_w.cpp
