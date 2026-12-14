"""Encoder Q/K/V linear as our own program: q, k, v = split(x @ W + b), written in the layout the attention reads.

tt-metal: 2D multicast matmul (48.9 us; LoFi, 16-bit accumulation, partial results accumulated in L1 over 10 inner
blocks) into one [1500, 3840] tensor, then nlp_create_qkv_heads (12.7 us), which reads every one of its 5,640 tiles
and writes it again. Here the program is fc1's (enc_fc1.py: every core holds the whole inner dimension of its rows,
an output sub-block is finished in one go in 32 bits) with the same single multiplier pass, and every core sends its
tiles straight to their pages of the three [1, 20, 1500, 64] tensors (kernels/eq_compute.cpp, eq_io.cpp; the weights
come as in fc1: efc1_w.cpp). Core column cx computes the heads 2cx and 2cx + 1 of q, k and v.

    k = QkvK(dev)
    wg = k.pack(w, bias)                # once per layer: w torch [1280, 3840], bias torch [3840]
    k.begin()                           # once per encoder run: a 3 KB state tensor on every core
    q, kk, v = k(x, wg)                 # x [1,1,1500,1280] block-sharded 10 x 10 (5 x 4 tiles)
    k.end()
"""
import os
import torch
import ttnn
import sram_decoder as S
from enc_fc1 import RLEAD, LANES, _alias, _cb, DM, DM1, NX, XW, M_MAX, CT, KT, XS, SLOT_TILES, SLOT, BIAS_OFF, NY, PIECE
from enc_fc1 import Pre, wloc, n_ack, delay_defs, early_defs, wout_defs

HERE = os.path.dirname(os.path.abspath(__file__))
BF16, BFP8, U32, TILE, RM = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.uint32, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

NG = 3                                        # groups of CT output tile columns per core: q, k, v
NT = NX * CT                                  # 40 tile columns each
OUT_B = NG * M_MAX * CT * 1088                # a core's 60 output tiles (8-bit)
NB = 3                                        # terms of the bias (5 significant bits each)
# the tag tensor (bytes), as enc_fc1's
T_W, T_ONE = NX * 16, NX * 16 + NG * NY * 16
T_DONE, T_SEM, T_DBG, TG_WORDS = T_ONE + 16, T_ONE + 32, T_ONE + 64, 640
T_COL = T_DBG + 128                           # QkvS: 2 x NY column tags (V, K), 16 B apart
T_KRDY = T_COL + 2 * NY * 16                  # QkvS: "this core's K tiles are packed" (eqs_io.cpp -> efc1_w.cpp)
T_ROW = T_KRDY + 16                           # SdpaO: M_MAX x NX row tags ("row m of core cx is in every core of the row")
T_VRDY = T_ROW + M_MAX * NX * 16              # QkvS, two lanes: "this core's V tiles are packed" (eqs2_dm.cpp)
assert T_VRDY + 16 <= TG_WORDS * 4
GORD = (2, 1, 0)                              # QkvS computes the groups in the order v, k, q


def top_bits(v, n=5):
    """v cut to its n most significant bits (towards zero), float64"""
    m, e = torch.frexp(v.double())
    return torch.ldexp(torch.trunc(m * 2 ** n) / 2 ** n, e)


def round_bits(v, n=5):
    """v rounded to n significant bits (to nearest), float64"""
    m, e = torch.frexp(v.double())
    return torch.ldexp(torch.round(m * 2 ** n) / 2 ** n, e)


class QkvK:
    def __init__(self, dev, rows=1500, d=1280, heads=20, ns=3, debug=False):
        """ns: weight slots per core (2 or 3; with 2 the slot of q is refilled with v behind the compute)."""
        assert d == KT * 32 and heads == NX * CT // 2 and 2 <= ns <= NG
        self.dev, self.ns, self.debug, self.heads, self.rows = dev, ns, debug, heads, rows
        self.o_out = NX * XS + ns * SLOT                        # scratch per core: x slots, weight slots, output tiles
        self.scr = self.o_out + OUT_B + 64                      # (+ room to align to 64 B)
        self.r = r = S.Ring(dev, NX, 10, 0, 0)
        self.mt = mt = -(-rows // 32)
        assert -(-mt // 10) == M_MAX
        self.m_rows = [max(0, min(M_MAX, mt - M_MAX * cy)) for cy in range(10)]
        self.noc = {(c.x, c.y): dev.worker_core_from_logical_core(c) for c in r.core_list}
        self.tg = None                                          # state tensor: begin() .. end()
        self.tg_spec = ttnn.TensorSpec([1, r.n, 1, TG_WORDS + 512], U32, RM, r.hs(TG_WORDS + 512, 1))
        self.scr_spec = ttnn.TensorSpec([1, r.n, 1, self.scr // 4], U32, RM, r.hs(self.scr // 4, 1))
        self.wg_spec = ttnn.TensorSpec([1, 1, NG * NY * NX, PIECE // 4], U32, RM, ttnn.DRAM_MEMORY_CONFIG)
        self.out_spec = ttnn.TensorSpec([1, heads, rows, d // heads], BFP8, TILE, ttnn.L1_MEMORY_CONFIG)
        self.c0 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
        # column j of the laid-out weights: core column cx, group g, tile column c -> column (g * 40 + 4 cx + c) of W
        self.perm = torch.tensor([(g * NT + CT * cx + c) * 32 + i for cx in range(NX) for g in range(NG) for c in range(CT)
                                  for i in range(32)])

    # ---- once per encoder run
    def begin(self):
        if self.tg is not None:
            return
        self.tg = ttnn.allocate_tensor_on_device(self.tg_spec, self.dev)
        kd = [ttnn.KernelDescriptor(
            kernel_source=f"{HERE}/kernels/eq_init.cpp", core_ranges=self.r.cores, compile_time_args=[],
            named_compile_time_args=[("tg_bytes", TG_WORDS * 4), ("t_one", T_ONE), ("ncol", NB)],
            runtime_args=[(c, [self.tg.buffer_address()]) for c in self.r.core_list], config=DM())]
        ttnn.generic_op([self.tg, self.tg], ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[]))   # (needs >= 2 tensors)

    def end(self):
        if self.tg is not None:
            ttnn.deallocate(self.tg)
            self.tg = None

    # ---- once per layer
    def pack(self, w, bias, keep=False):
        """w: torch [1280, 3840] (q | k | v), bias: torch [3840]. The weights are rounded to 8 bits on the host and
        laid out by efc1_pack.cpp; the bias as NB terms of 5 significant bits (rows 0.. of a bfloat16 tile).
        keep: self.last_q = the stored (weights [1280, 3840], bias [3840]) in the order of w."""
        dev = self.dev
        assert tuple(w.shape) == (KT * 32, NG * NT * 32), w.shape
        wp = w.float()[:, self.perm].contiguous()
        bp = bias.double().reshape(-1)[self.perm]
        b = torch.zeros(1, 1, 32, NG * NT * 32)
        rest = bp.clone()
        for i in range(NB):                                     # (the last term takes what bfloat16 holds of the rest)
            t = top_bits(rest) if i < NB - 1 else rest
            b[0, 0, i] = t.float()
            rest = rest - b[0, 0, i].double()
        wt = ttnn.from_torch(wp.reshape(1, 1, KT * 32, -1), dtype=BFP8, layout=TILE)
        bt = ttnn.from_torch(b, dtype=BF16, layout=TILE)
        if keep:
            inv = torch.empty_like(self.perm)
            inv[self.perm] = torch.arange(len(self.perm))
            self.last_q = (ttnn.to_torch(wt).double()[0, 0][:, inv], ttnn.to_torch(bt).double()[0, 0, :NB].sum(0)[inv])
        wt, bt = (ttnn.to_device(t, dev, memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in (wt, bt))
        wg = ttnn.allocate_tensor_on_device(self.wg_spec, dev)
        ct = []
        for t in (wt, bt, wg):
            ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        kd = [ttnn.KernelDescriptor(
            kernel_source=f"{HERE}/kernels/efc1_pack.cpp", core_ranges=self.c0, compile_time_args=ct,
            named_compile_time_args=[("cb_buf", 0), ("slot", SLOT), ("kt", KT), ("nt", NG * NT), ("ct", CT), ("w_tile", 1088),
                                     ("b_tile", 2048), ("piece", PIECE), ("ny", NY), ("ng", NG)],
            runtime_args=[(ttnn.CoreCoord(0, 0), [wt.buffer_address(), bt.buffer_address(), wg.buffer_address()])], config=DM())]
        ttnn.generic_op([wt, bt, wg], ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[_cb(0, U32, SLOT, SLOT, self.c0)]))
        ttnn.synchronize_device(dev)
        ttnn.deallocate(wt)
        ttnn.deallocate(bt)
        return wg

    # ---- per call
    def program(self, x, outs, scr, wg):
        r, lc = self.r, self.r.cores
        pad = (-scr.buffer_address()) % 64
        base = scr.buffer_address() + pad
        tg = self.tg.buffer_address()
        assert x.buffer_address() % 16 == 0 and tg % 16 == 0 and all(t.buffer_address() % 16 == 0 for t in outs)
        XG, W, OUT, ONE, RX, TOK, B0 = 0, 1, 2, 3, 4, 5, 6
        ns = self.ns
        cbs = [_alias(XG, scr, pad, NX * XS, BF16, 2048), _alias(W, scr, pad + NX * XS, ns * SLOT, BFP8, 1088),
               _alias(OUT, scr, pad + self.o_out, OUT_B, BFP8, 1088),
               _alias(ONE, self.tg, TG_WORDS * 4, 2048, BF16, 2048), _cb(RX, U32, 64, 4 * 64, lc), _cb(TOK, U32, 64, 16 * 64, lc)]
        cbs += [_alias(B0 + g, scr, pad + NX * XS + g * SLOT + BIAS_OFF, CT * 2048, BF16, 2048) for g in range(ns)]
        px = sorted({p.x for p in self.noc.values()})
        py = sorted({p.y for p in self.noc.values()})
        io_rt, w_rt = [], []
        for c in r.core_list:
            p = self.noc[(c.x, c.y)]
            top = self.noc[(c.x, 0)]
            io_rt.append((c, [c.x, c.y, px[0], p.y, px[-1], p.y, NX, x.buffer_address(), base, tg, top.x, top.y,
                              self.m_rows[c.y], base + self.o_out] + [t.buffer_address() for t in outs]))
            # NoC 1: the rectangle from its far corner
            w_rt.append((c, [c.y, p.x, py[-1], p.x, py[0], NY, base + NX * XS, tg, c.y * NX + c.x, wg.buffer_address()]))
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True,
                                           dst_full_sync_en=False)
        named = [("cb_xg", XG), ("cb_w", W), ("cb_b0", B0), ("cb_one", ONE), ("cb_out", OUT), ("cb_rx", RX), ("cb_tok", TOK),
                 ("m_max", M_MAX), ("xw", XW), ("nx", NX), ("ct", CT), ("ng", NG), ("ns", ns), ("slot_tiles", SLOT_TILES)]
        io_named = [("cb_rx", RX), ("cb_tok", TOK), ("xs", XS), ("slot", SLOT), ("piece", PIECE), ("nx", NX), ("ny", NY), ("ng", NG),
                    ("ns", ns), ("t_w", T_W), ("t_one", T_ONE), ("t_done", T_DONE), ("t_sem", T_SEM), ("t_dbg", T_DBG),
                    ("m_max", M_MAX), ("ct", CT), ("tile_b", 1088), ("mt", self.mt)]
        dbg = [("EF_DEBUG", "1")] if self.debug else []
        out_ct = []
        for t in outs:
            out_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/eq_compute.cpp", core_ranges=lc, compile_time_args=[],
                                    named_compile_time_args=named, defines=[],
                                    runtime_args=[(c, [self.m_rows[c.y], tg + T_DONE]) for c in r.core_list], config=cfg),
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/eq_io.cpp", core_ranges=lc, compile_time_args=out_ct,
                                    named_compile_time_args=io_named, defines=dbg, runtime_args=io_rt, config=DM()),
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/efc1_w.cpp", core_ranges=lc,
                                    compile_time_args=list(ttnn.TensorAccessorArgs(wg).get_compile_time_args()),
                                    named_compile_time_args=io_named, defines=[("EF_WCHAIN", "1"), ("EF_RLEAD", RLEAD)] + dbg + wout_defs(),
                                    runtime_args=w_rt, config=DM1())]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)

    def __call__(self, x, wg):
        """x: bfloat16 [1,1,rows,1280], block-sharded as the residual stream. Returns q, k, v [1, heads, rows, 64]
        (8-bit, L1 interleaved): what nlp_create_qkv_heads returns."""
        dev = self.dev
        outs = [ttnn.allocate_tensor_on_device(self.out_spec, dev) for _ in range(NG)]
        scr = ttnn.allocate_tensor_on_device(self.scr_spec, dev)
        ttnn.generic_op([x, wg, self.tg, scr] + outs, self.program(x, outs, scr, wg))
        ttnn.deallocate(scr)
        return outs

    def ticks(self):
        """debug=True: wall-clock ticks of the data movement kernels of the last call, [cores, 32]
        (words 0..15: eq_io.cpp, 16..31: efc1_w.cpp)."""
        w = ttnn.to_torch(self.tg).to(torch.int64).reshape(self.r.n, TG_WORDS + 512)[:, T_DBG // 4:T_DBG // 4 + 32] & 0xFFFFFFFF
        return w


class QkvS(QkvK):
    """Q/K/V for our attention program (enc_sdpa.SdpaK): the groups are computed in the order V, K, Q (2 weight
    slots), and nothing is written to pages. Core (cx, cy) computes the heads 2cx, 2cx + 1 for its tile rows; K and V
    go into per-core arenas that every core of a column holds completely (each core multicasts its tiles down the
    column while the next group is computed), Q stays where it was computed. V is rounded to 5 significant bits
    (kernels/eqs_compute.cpp, eqs_io.cpp). The weights of q must contain the attention's scale.

        q, ka, va = k(x, wg)       per core: q [2 heads x 5 tile rows x 2], ka [2 heads x 2 x 47], va [47 x 5]
    """

    def __init__(self, dev, rows=1500, d=1280, heads=20, debug=False, lanes=None):
        super().__init__(dev, rows, d, heads, ns=2, debug=debug)
        self.lanes = LANES if lanes is None else lanes
        r, mt = self.r, self.mt
        self.scr = NX * XS + self.ns * SLOT + 64
        self.scr_spec = ttnn.TensorSpec([1, r.n, 1, self.scr // 4], U32, RM, r.hs(self.scr // 4, 1))
        scr_pre = self.scr - SLOT                               # with V's and Q's weights in the slot that outlives the programs
        self.scr_spec_pre = ttnn.TensorSpec([1, r.n, 1, scr_pre // 4], U32, RM, r.hs(scr_pre // 4, 1))
        self.perm = torch.tensor([(GORD[g] * NT + CT * cx + c) * 32 + i for cx in range(NX) for g in range(NG) for c in range(CT)
                                  for i in range(32)])
        self.pad = mt * 32 - rows                                # padding rows of the last key tile
        assert self.pad % 4 == 0 and self.pad < 16
        self.q_spec = ttnn.TensorSpec([1, 1, r.n * 2 * M_MAX * 32, 64], BFP8, TILE, r.hs(64, 2 * M_MAX * 32))
        self.ka_spec = ttnn.TensorSpec([1, 1, r.n * 4 * 32, mt * 32], BFP8, TILE, r.hs(mt * 32, 4 * 32))
        self.va_spec = ttnn.TensorSpec([1, 1, r.n * mt * 32, 160], BFP8, TILE, r.hs(160, mt * 32))   # [v head 0 | 1 | v head 1]

    def program(self, x, outs, scr, wg, pre=None):
        """pre: an enc_fc1.Pre after begin(): the weights of V (fetched ahead, if its word says so) and then of Q
        live there, the scratch has one slot (K's) instead of two."""
        r, lc = self.r, self.r.cores
        q, ka, va = outs
        assert pre is None or self.lanes, "the slot that outlives the programs: two lanes only"
        locs = [1 + g % self.ns for g in range(NG)] if pre is None else [0, 1, 0]
        nsl, WP = max(locs), 12
        pad = (-scr.buffer_address()) % 64
        base = scr.buffer_address() + pad
        tg = self.tg.buffer_address()
        assert x.buffer_address() % 16 == 0 and tg % 16 == 0 and all(t.buffer_address() % 16 == 0 for t in outs)
        XG, W, Q, ONE, RX, TOK, KA, VA, B0 = 0, 1, 2, 3, 4, 5, 6, 7, 8
        ns, tcb = self.ns, ttnn.cb_descriptor_from_sharded_tensor
        cbs = [_alias(XG, scr, pad, NX * XS, BF16, 2048), _alias(W, scr, pad + NX * XS, nsl * SLOT, BFP8, 1088),
               tcb(Q, q), tcb(KA, ka), tcb(VA, va),
               _alias(ONE, self.tg, TG_WORDS * 4, 2048, BF16, 2048), _cb(RX, U32, 64, 4 * 64, lc), _cb(TOK, U32, 64, 16 * 64, lc)]
        # (B0 + slot code: the bias tiles of the weight slots)
        cbs += [_alias(B0 + 1 + g, scr, pad + NX * XS + g * SLOT + BIAS_OFF, CT * 2048, BF16, 2048) for g in range(nsl)]
        if pre is not None:
            cbs += [_alias(WP, pre.t, 0, SLOT, BFP8, 1088), _alias(B0, pre.t, BIAS_OFF, CT * 2048, BF16, 2048)]
        wl_named = [("wloc", wloc(locs)), ("n_ack", n_ack(locs)), ("cb_wp", WP)]
        px = sorted({p.x for p in self.noc.values()})
        py = sorted({p.y for p in self.noc.values()})
        io_rt, w_rt = [], []
        for c in r.core_list:
            p = self.noc[(c.x, c.y)]
            top = self.noc[(c.x, 0)]
            io_rt.append((c, [c.x, c.y, px[0], p.y, px[-1], p.y, NX, x.buffer_address(), base, tg, top.x, top.y,
                              self.m_rows[c.y], p.x, py[0], p.x, py[-1], NY, ka.buffer_address(), va.buffer_address(), c.y * M_MAX]))
            w_rt.append((c, [c.y, p.x, py[-1], p.x, py[0], NY, base + NX * XS, tg, c.y * NX + c.x, wg.buffer_address(),
                             ka.buffer_address(), c.y * M_MAX, self.m_rows[c.y]]))
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True,
                                           dst_full_sync_en=False)
        named = [("cb_xg", XG), ("cb_w", W), ("cb_b0", B0), ("cb_one", ONE), ("cb_q", Q), ("cb_ka", KA), ("cb_va", VA), ("cb_rx", RX),
                 ("cb_tok", TOK), ("m_max", M_MAX), ("xw", XW), ("nx", NX), ("ct", CT), ("ng", NG), ("ns", ns), ("slot_tiles", SLOT_TILES),
                 ("kt", self.mt), ("pad", self.pad)] + wl_named
        io_named = [("cb_rx", RX), ("cb_tok", TOK), ("xs", XS), ("slot", SLOT), ("piece", PIECE), ("nx", NX), ("ny", NY), ("ng", NG),
                    ("ns", ns), ("t_w", T_W), ("t_one", T_ONE), ("t_done", T_DONE), ("t_sem", T_SEM), ("t_dbg", T_DBG), ("t_col", T_COL),
                    ("t_krdy", T_KRDY), ("m_max", M_MAX), ("ct", CT), ("tile_b", 1088), ("mt", self.mt), ("kt", self.mt), ("pad", self.pad)]
        dbg = [("EF_DEBUG", "1")] if self.debug else []
        early = early_defs("compute") if self.lanes else []      # (ENC_EARLY: two lanes only)
        cdbg = [("EQ_DEBUG", str((T_DBG - T_DONE) // 4))] if self.debug and self.lanes else []
        cmp = ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/eqs_compute.cpp", core_ranges=lc, compile_time_args=[],
                                    named_compile_time_args=named, defines=early + cdbg,
                                    runtime_args=[(c, [self.m_rows[c.y], tg + T_DONE, c.y * M_MAX]) for c in r.core_list], config=cfg)
        if self.lanes:                                          # kernels/eqs2_dm.cpp on both processors
            tail = [0, 0] if pre is None else [pre.addr, Pre.wid(wg)]
            rt = [[], []]
            for c in r.core_list:
                p, h0, h1 = self.noc[(c.x, c.y)], self.noc[(c.x, 0)], self.noc[(c.x, 1)]
                rects = ([px[0], p.y, px[-1], p.y, p.x, py[0], p.x, py[-1]],        # NoC 0: row, column
                         [px[-1], p.y, px[0], p.y, p.x, py[-1], p.x, py[0]])        # NoC 1: from the far corner
                for i in range(2):
                    rt[i].append((c, [c.x, c.y] + rects[i] + [x.buffer_address(), base, tg, self.m_rows[c.y], ka.buffer_address(),
                                                              va.buffer_address(), c.y * M_MAX, c.y * NX + c.x, wg.buffer_address(),
                                                              h0.x, h0.y, h1.x, h1.y] + tail))
            wct = list(ttnn.TensorAccessorArgs(wg).get_compile_time_args())
            dm = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/eqs2_dm.cpp", core_ranges=lc, compile_time_args=wct,
                                        named_compile_time_args=io_named + wl_named[:2] + [("t_vrdy", T_VRDY)],
                                        defines=[("PROC", str(i)), ("LANE_RD", os.environ.get("LANE_RD", "2")),
                                                 ("LANE_LINK", os.environ.get("LANE_LINK", "true"))] + dbg
                                        + delay_defs("eqs", i) + early_defs("dm" if self.debug else "", i) + wout_defs(),
                                        runtime_args=rt[i], config=(DM, DM1)[i]()) for i in range(2)]
            return ttnn.ProgramDescriptor(kernels=[cmp] + dm, semaphores=[], cbs=cbs)
        kd = [cmp,
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/eqs_io.cpp", core_ranges=lc, compile_time_args=[],
                                    named_compile_time_args=io_named, defines=dbg, runtime_args=io_rt, config=DM()),
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/efc1_w.cpp", core_ranges=lc,
                                    compile_time_args=list(ttnn.TensorAccessorArgs(wg).get_compile_time_args()),
                                    named_compile_time_args=io_named, defines=[("EF_WCHAIN", "1"), ("EF_RLEAD", RLEAD), ("EQS_KSEND", "1")] + dbg
                                    + wout_defs(),
                                    runtime_args=w_rt, config=DM1())]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)

    def __call__(self, x, wg, pre=None):
        """x: bfloat16 [1,1,rows,1280], block-sharded as the residual stream. Returns q, the K arena, the V arena.
        pre: see program()."""
        dev = self.dev
        self.calls = getattr(self, "calls", 0) + 1
        try:                                                    # (the scratch first: it needs the largest free block)
            if os.environ.get("EQS_MEM") and self.calls <= 3:
                v = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
                print(f"L1 before call {self.calls}:", sorted((int(b["address"]), int(b["size"]), b["allocated"]) for b in v.block_table), flush=True)
            scr = ttnn.allocate_tensor_on_device(self.scr_spec if pre is None else self.scr_spec_pre, dev)
            outs = [ttnn.allocate_tensor_on_device(s, dev) for s in (self.q_spec, self.ka_spec, self.va_spec)]
        except RuntimeError:
            v = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
            print(f"L1 blocks at call {self.calls} (address, size, allocated):", [(int(b["address"]), int(b["size"]), b["allocated"]) for b in v.block_table], flush=True)
            raise
        ttnn.generic_op([x, wg, self.tg, scr] + outs + ([] if pre is None else [pre.t]), self.program(x, outs, scr, wg, pre))
        ttnn.deallocate(scr)
        return outs
