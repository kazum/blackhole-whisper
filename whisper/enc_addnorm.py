"""Encoder "add + layer norm" as our own program: h1 = h + o and x = h1 * rsqrt(mean(h1^2) + eps) in one launch.

tt-metal runs the residual addition (6.5 us) and the layer norm (20.9 us: mean, x - mean, its square, variance,
1 / sqrt, scale, gamma, beta - six passes over the shard, each packed and read back) as two programs. Here the
frame's mean is not computed: the residual stream carries none (enc_variants knob dc: the stream's writers are
centered on the host, which a layer norm cannot tell apart), and gamma, beta and a centering of the reader's weights
are folded into the matmul behind the norm (enc_variants knob an). What is left is one addition, the frames' sums of
squares (per core as the diagonal of X X^T, exchanged between the 10 cores of a core row as 1.3 KB), one rsqrt and
one multiplication (kernels/ean_compute.cpp, kernels/ean_io.cpp).

    k = AddNorm(dev)
    k.begin()                 # once per encoder run: a 77 KB state tensor on every core (constants, slots, scratch)
    h1, x = k(h, o)           # h, o [1,1,1500,1280] block-sharded 10 x 10 (5 x 4 tiles); h1 = h + o, x normalized
    x = k(h)                  # without the addition
    k.end()
"""
import os
import struct
import torch
import ttnn
import sram_decoder as S

HERE = os.path.dirname(os.path.abspath(__file__))
BF16, F32, U32, TILE, RM = ttnn.bfloat16, ttnn.float32, ttnn.uint32, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
NX, NY, XW, M_MAX = 10, 10, 4, 5
# ENC_XG=1 (default): the exchange in the form the NoC documentation guarantees (kernels/ean_xg.h): each of the two
# writes per destination one 64-byte row longer, that row = four tag words, one in the last 16-byte unit of each of
# the packet's four write streams; the receiver waits for all eight. The tag value is a generation counted per
# program on every core (no clearing). The slots move 1408 bytes apart (the last slot's
# 4096-byte tile read then reaches 384 bytes into O_T: rows of a face 3 nothing uses). No L1 beyond the state tensor.
# ENC_XG=0: the earlier form (one tag word behind the second write, 1360-byte slots), the same kernel binaries.
XG = os.environ.get("ENC_XG", "1") == "1"
SLOT, TAG = (1408 if XG else 1360), 1344      # slot stride (bytes sent per core: rows 0..4 of faces 0 and 1 of a float32 tile, tags)
assert TAG + (64 if XG else 16) <= SLOT and 9 * SLOT + 4096 <= 16384 + 384


def xg_defs(noc_y=None):
    """defines of the kernels that send or receive the exchange (ean_io, ean_init, efn2_dm, efn_io, efn_w).
    ENC_XG_LATE=<ticks>:<x>,<y> (test only): logical core (x, y) sends its second writes first and its first writes
    <ticks> later, on every exchange (noc_y: the NoC y of logical row y, for the comparison in the kernels)."""
    d = [("ENC_XG", "1")] if XG else []
    if XG and os.environ.get("XG_EXP"):                      # measurement only, NOT guaranteed (kernels/ean_xg.h)
        d.append(("XG_EXP", os.environ["XG_EXP"]))
    if XG and os.environ.get("XG_PROBE"):                    # debug only: arrival ticks of the two writes per slot
        d.append(("XG_PROBE", "1"))
    late = os.environ.get("ENC_XG_LATE")
    if late and noc_y is not None:
        t, xy = late.split(":")
        x, y = (int(v) for v in xy.split(","))
        d += [("XG_LATE_TICKS", str(int(t))), ("XG_LATE_CX", str(x)), ("XG_LATE_NY", str(noc_y(x, y)))]
    return d
# the state tensor (bytes)
O_DBG, O_GO, O_I, O_SEL = 0, 192, 256, 2304  # O_GO: processor 0 -> processor 1 of the data movement
O_OWN = O_SEL + M_MAX * 2048                  # 12544
O_SL = O_OWN + 4096                           # 16640: 10 slots, SLOT apart, each read as a 4096-byte tile
O_T = O_SL + 16384                            # 33024: r (one tile) + room for the views that start up to 4 face rows later
O_GM = O_T + 4352                             # 37376
O_RC = O_GM + M_MAX * 4096                    # 57856
ST_BYTES = O_RC + M_MAX * 4096                # 78336
bits = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
# The sums of squares and r pass through the source registers of the FPU (about 11 significant bits, truncated) four
# times; measured on 1500 frames (ean_test.py) the applied r comes out 0.072% high on average. The mean of the squares
# is raised by twice that to take the bias out.
Q_GAIN = 1.00144


def _alias(cb, tensor, off, nbytes, dtype, page):
    d = ttnn.cb_descriptor_from_sharded_tensor(cb, tensor, address_offset=off, total_size=nbytes)
    d.format_descriptors = [ttnn.CBFormatDescriptor(cb, dtype, page, ttnn.TileDescriptor(32, 32))]
    return d


def _cb(index, dtype, page, total, cores):
    return ttnn.CBDescriptor(total_size=total, core_ranges=cores,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])


DM = lambda: ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default,
                                               noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
DM1 = lambda: ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default,
                                                noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
NOC_W = 17                                    # columns of the Blackhole NoC torus (NoC 0 runs towards larger x, NoC 1 back)


class AddNorm:
    def __init__(self, dev, rows=1500, d=1280, eps=1e-5, debug=False, gfid=None, split="near", halves=True):
        """split: which NoC carries a core's partial sums to which core of its row. "near": 5 destinations each, every
        one on the NoC with the shorter way; "far": the opposite (to measure); None: all on NoC 0.
        halves: the partial sums as two writes of 320 / 336 bytes per destination instead of one of 1360."""
        assert d == NX * XW * 32
        self.dev, self.d, self.eps, self.debug, self.gfid, self.split, self.halves = dev, d, eps, debug, gfid, split, halves
        self.r = r = S.Ring(dev, NX, NY, 0, 0)
        mt = -(-rows // 32)
        assert -(-mt // NY) == M_MAX
        self.m_rows = [max(0, min(M_MAX, mt - M_MAX * cy)) for cy in range(NY)]
        self.noc = {(c.x, c.y): dev.worker_core_from_logical_core(c) for c in r.core_list}
        self.st = None                                          # state tensor: begin() .. end()
        self.st_spec = ttnn.TensorSpec([1, r.n, 1, ST_BYTES // 4], U32, RM, r.hs(ST_BYTES // 4, 1))

    # ---- once per encoder run
    def begin(self):
        if self.st is not None:
            return
        self.st = ttnn.allocate_tensor_on_device(self.st_spec, self.dev)
        kd = [ttnn.KernelDescriptor(
            kernel_source=f"{HERE}/kernels/ean_init.cpp", core_ranges=self.r.cores, compile_time_args=[], defines=xg_defs(),
            named_compile_time_args=[("o_i", O_I), ("o_sel", O_SEL), ("o_zero_end", O_OWN), ("m_max", M_MAX), ("nx", NX),
                                     ("slot", SLOT), ("tag", TAG), ("o_own", O_OWN), ("o_sl", O_SL)],
            runtime_args=[(c, [self.st.buffer_address()]) for c in self.r.core_list], config=DM())]
        ttnn.generic_op([self.st, self.st], ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[]))   # (needs >= 2 tensors)

    def end(self):
        if self.st is not None:
            ttnn.deallocate(self.st)
            self.st = None

    def noc_y(self, x, y):
        return self.noc[(x, y)].y

    def dests(self, c):
        """NoC x of the cores of c's row that get c's partial sums from processor 0 (NoC 0) and from processor 1."""
        px = [self.noc[(cx, c.y)].x for cx in range(NX)]
        # hops on NoC 0 minus hops on NoC 1; the own slot (0 hops) always on NoC 0
        order = sorted(range(NX), key=lambda t: (t != c.x, ((px[t] - px[c.x]) % NOC_W) - ((px[c.x] - px[t]) % NOC_W)))
        n0 = NX if self.split is None else NX // 2
        d0, d1 = order[:n0], order[n0:]
        if self.split == "far":
            d0, d1 = [c.x] + d1[:n0 - 1], d1[n0 - 1:] + d0[1:]
        return [px[t] for t in d0], [px[t] for t in d1]

    # ---- per call
    def program(self, h, o, h1, x):
        r, lc = self.r, self.r.cores
        st = self.st.buffer_address()
        assert st % 16 == 0, st
        H, O, H1, X, I, SEL, GM, OWN, SL, T, TV, RC, HS, RX, TX = range(15)
        tcb = ttnn.cb_descriptor_from_sharded_tensor
        al = lambda cb, off, n, dtype, page: _alias(cb, self.st, off, n, dtype, page)
        cbs = [tcb(H, h), tcb(X, x),
               al(I, O_I, 2048, BF16, 2048), al(SEL, O_SEL, M_MAX * 2048, BF16, 2048),
               al(GM, O_GM, M_MAX * 4096, F32, 4096), al(OWN, O_OWN, 4096, F32, 4096),
               al(SL, O_SL, 12 * SLOT, F32, SLOT), al(T, O_T, 4096, F32, 4096),
               al(TV, O_T, 4352, F32, 64), al(RC, O_RC, M_MAX * 4096, F32, 4096),
               _cb(HS, U32, 64, 4 * 64, lc), _cb(RX, U32, 64, 4 * 64, lc), _cb(TX, U32, 64, 4 * 64, lc)]
        defs = [("EAN_DEBUG", "1")] if self.debug else []
        cdefs = list(defs) + ([("EAN_GFID", self.gfid)] if self.gfid else [])
        assert self.halves or not XG, "ENC_XG: halves only"
        xdefs = xg_defs(self.noc_y)
        if o is None:
            cdefs.append(("EAN_NO_ADD", "1"))
            H1 = H
        else:
            cbs += [tcb(O, o), tcb(H1, h1)]
        named = [("cb_h", H), ("cb_o", O), ("cb_h1", H1), ("cb_x", X), ("cb_i", I), ("cb_sel", SEL), ("cb_gm", GM), ("cb_own", OWN),
                 ("cb_sl", SL), ("cb_t", T), ("cb_tv", TV), ("cb_rc", RC), ("cb_hs", HS), ("cb_rx", RX), ("cb_tx", TX),
                 ("xw", XW), ("nx", NX), ("inv_n", bits(Q_GAIN / self.d)), ("eps", bits(self.eps))]
        io_named = [("cb_rx", RX), ("cb_tx", TX), ("nx", NX), ("slot", SLOT), ("tag", TAG), ("o_own", O_OWN), ("o_sl", O_SL), ("o_dbg", O_DBG),
                    ("o_go", O_GO), ("halves", int(self.halves))]
        io_rt, io1_rt = [], []
        for c in r.core_list:
            d0, d1 = self.dests(c)
            head = [c.x, st, self.noc[(c.x, c.y)].y]
            io_rt.append((c, head + [len(d0)] + d0))
            io1_rt.append((c, head + [len(d1)] + d1))
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
                                           dst_full_sync_en=False)
        kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/ean_compute.cpp", core_ranges=lc, compile_time_args=[],
                                    named_compile_time_args=named, defines=cdefs,
                                    runtime_args=[(c, [self.m_rows[c.y], st + O_DBG]) for c in r.core_list], config=cfg),
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/ean_io.cpp", core_ranges=lc, compile_time_args=[],
                                    named_compile_time_args=io_named, defines=defs + xdefs + [("EAN_MAIN", "1")], runtime_args=io_rt,
                                    config=DM()),
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/ean_io.cpp", core_ranges=lc, compile_time_args=[],
                                    named_compile_time_args=io_named, defines=defs + xdefs, runtime_args=io1_rt, config=DM1())]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)

    def __call__(self, h, o=None):
        """h (and o): bfloat16, block-sharded as the encoder's residual stream. Returns (h + o, x), or x when o is None."""
        dev = self.dev
        assert len(h.shape) == 4 and (o is None or len(o.shape) == 4), "4D tensors"
        spec = ttnn.TensorSpec(list(h.shape), BF16, TILE, h.memory_config())
        if o is None:
            x = ttnn.allocate_tensor_on_device(spec, dev)
            ttnn.generic_op([h, self.st, x], self.program(h, None, None, x))
            return x
        h1 = ttnn.allocate_tensor_on_device(spec, dev)
        x = ttnn.allocate_tensor_on_device(spec, dev)
        ttnn.generic_op([h, o, self.st, h1, x], self.program(h, o, h1, x))
        return h1, x

    def probe(self):
        """XG_PROBE=1 (with debug): per core [21] = tick when slot 0..9 was complete, 10 unused, then the start of
        the wait (processor 0's own clock)"""
        w = ttnn.to_torch(self.st).to(torch.int64).reshape(self.r.n, ST_BYTES // 4)[:, (O_OWN + 2048) // 4:(O_OWN + 2048) // 4 + 21]
        return w & 0xFFFFFFFF

    def ticks(self):
        """debug=True: wall-clock ticks of the last call, [cores, 32]: words 0..15 ean_compute.cpp, 16..25 ean_io.cpp on
        processor 0, 26..31 on processor 1"""
        return ttnn.to_torch(self.st).to(torch.int64).reshape(self.r.n, ST_BYTES // 4)[:, O_DBG // 4:O_DBG // 4 + 32] & 0xFFFFFFFF
