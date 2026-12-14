"""Encoder self-attention as our own program: every core computes the heads 2cx, 2cx + 1 for its query tile rows from
operands that are resident in its L1 (enc_qkv.QkvS: Q, the column's K and V), and packs the result into its shard
of the block-sharded [1500, 1280] tensor out_proj reads (kernels/esd_compute.cpp; no data movement kernel).

tt-metal's program (104 us): the scores are packed, re-read for a row maximum and for the exp, P @ V needs two
passes because V is read as it is, the heads are spread over the grid by query chunks and everything goes through
pages. Here: exp(score - C) with a fixed C (no maximum), one pass for P @ [V | 1], normalisation on the SFPU.

    sd = SdpaK(dev)
    out = sd(q, ka, va, mem_config)        # q, ka, va from QkvS; out bfloat16 [1, 1, rows, d], block-sharded
"""
import os
import numpy as np
import torch
import ttnn
import sram_decoder as S
from enc_fc1 import RLEAD, wout_defs, _alias, _cb, DM, DM1, M_MAX, NX, NY, XW, CT, KT, XS, SLOT, SLOT_TILES, BIAS_OFF, PIECE

HERE = os.path.dirname(os.path.abspath(__file__))
BF16, BFP8, TILE, U32, RM = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
A_EXP, B_EXP = np.float32(256.0 * 1.4426950408889634), np.float32(32500.818359375)
FID = {"lofi": 0, "hifi2": 2, "hifi3": 3, "hifi4": 4}
# ENC_E7: the (head, query tile row) jobs of the busiest cores spread over more cores (kernels/e7_help.h). Every core
# column has 94 jobs: 10 on each of its cores 0..8, 4 on core 9. "full": cores 0..8 give up their job (head 1, row 4);
# core 9 takes those of cores 5..8 (8 jobs), the column's helper in the spare core column (x = 10, y = column) those of
# cores 0..4 (5 jobs, with the head's K and V read from core 9 first). Same arithmetic, same bits; at most 9 jobs.
# Default "full" (ENC_E7=off: as before). Probes: "last" = only cores 5..8 -> core 9 (correctness step); "xfer" = no job moves, only the
# helpers' reads (the traffic of "full"). ENC_E7_COLS: the columns that take part (default all).
E7 = os.environ.get("ENC_E7", "full")
assert E7 in ("off", "full", "last", "xfer"), E7
E7_COLS = [int(c) for c in os.environ.get("ENC_E7_COLS", "0,1,2,3,4,5,6,7,8,9").split(",") if c != ""]
# the core of column cx the helper (10, cx) reads K and V from: "diag" = (cx, cx), on the helper's own core row (with
# one source row for all, the ten helpers' data shared one row's links: 12 - 32 us instead of ~4); or a core row
E7_KV = os.environ.get("ENC_E7_KV", "diag")
E7_STAMP = os.environ.get("ENC_E7_STAMP", "0") == "1"   # probe: wall-clock stamps (Pre words SLOT + 32 .. 63)
CB_GO, CB_DONE = 5, 6


class SdpaK:
    def __init__(self, dev, rows=1500, d=1280, heads=20, c=48.0, fq="hifi2", fv="lofi", k1=40):
        """c: exp(score - c). Scores up to c + 0.7 are exact, larger ones count as c + 0.7; scores below c - 88 count
        as -inf, and a query whose largest score is below about c - 80 loses precision (measured range of the scores
        over 4 clips x 32 layers: -32 .. +20; row maxima: score_range.py).
        fq / fv: multiplier passes of the scores / of the values."""
        assert d == NX * 4 * 32 and heads == 2 * NX
        self.dev, self.rows, self.d = dev, rows, d
        self.r = r = S.Ring(dev, NX, NY, 0, 0)
        self.noc = {(c_.x, c_.y): dev.worker_core_from_logical_core(c_) for c_ in r.core_list}
        self.mt = mt = -(-rows // 32)
        assert -(-mt // NY) == M_MAX
        self.m_rows = [max(0, min(M_MAX, mt - M_MAX * cy)) for cy in range(NY)]
        self.c, self.fq, self.fv, self.k1 = float(c), FID[fq], FID[fv], k1
        self.bc = int(np.float32(B_EXP - A_EXP * np.float32(c)).view(np.uint32))
        self.p_spec = ttnn.TensorSpec([1, 1, r.n * 32, mt * 32], BF16, TILE, r.hs(mt * 32, 32))

    def program(self, q, ka, va, p, out, pf=None):
        """pf = (enc_fc1.Pre, weights, their program's state tensor address, offset of its weight tags, of the word
        the tags are copied from): the program's two data movement processors, which it has no other use for, fetch
        group 0 of those weights into the slot that outlives the programs (kernels/epf_dm.cpp)."""
        r, tcb = self.r, ttnn.cb_descriptor_from_sharded_tensor
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True,
                                           dst_full_sync_en=False)
        named = [("cb_q", 0), ("cb_k", 1), ("cb_v", 2), ("cb_p", 3), ("cb_out", 4), ("m_max", M_MAX), ("kt", self.mt), ("k1", self.k1),
                 ("exp_bc", self.bc), ("fid_qk", self.fq), ("fid_pv", self.fv)]
        if E7 != "off":
            return self.program_e7(q, ka, va, p, out, pf, cfg, named)
        kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/esd_compute.cpp", core_ranges=r.cores, compile_time_args=[],
                                    named_compile_time_args=named, defines=[],
                                    runtime_args=[(c, [self.m_rows[c.y]]) for c in r.core_list], config=cfg)]
        if pf is not None:
            import enc_fc1
            pre, wg, tg2, t_w2, t_one2 = pf
            kd += enc_fc1.prefetch_kernels(pre, wg, tg2, t_w2, t_one2, self.noc, r)
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[tcb(0, q), tcb(1, ka), tcb(2, va), tcb(3, p), tcb(4, out)])

    def e7_plan(self):
        """{logical core (x, y): (job words, n_own, [(owner (x, y), q tile, o tile) of the moved jobs])}; the helper of
        column cx is (10, cx). Tile indices: Q (h, m) at (h M_MAX + m) 2, the result (m, 2h) at m 4 + 2h."""
        plan = {}
        w = lambda h, qi, oi: h | qi << 8 | oi << 16
        own = lambda cy, skip: [w(h, (h * M_MAX + m) * 2, m * 4 + 2 * h) for h in range(2) for m in range(self.m_rows[cy])
                                if not (skip and h == 1 and m == M_MAX - 1)]
        Q14, O14 = (1 * M_MAX + M_MAX - 1) * 2, (M_MAX - 1) * 4 + 2           # the moved job (h 1, m 4) of its owner
        for cx in range(NX):
            on = cx in E7_COLS and E7 in ("full", "last")
            to_last = list(range(5, 9)) if on else []
            to_help = list(range(0, 5)) if on and E7 == "full" else []
            for cy in range(NY):
                jw = own(cy, cy in to_last + to_help)
                plan[(cx, cy)] = (jw, len(jw), [])
            # core 9: its own 4 jobs, then those of cores 5..8 in the free Q slots / result tiles of its shard
            assert self.m_rows[NY - 1] == 2
            jw, n, mv = plan[(cx, NY - 1)]
            for i, cy in enumerate(to_last):
                qi, oi = [4, 6, 8, 14][i], [8, 10, 12, 14][i]
                jw.append(w(1, qi, oi))
                mv.append(((cx, cy), qi, oi))
            # the helper: head 1, rows of cores 0..4 in its (otherwise unused) slots of Q (h 1, m j) / result (m j, 2)
            hj, hm = [], []
            for j, cy in enumerate(to_help):
                qi, oi = (M_MAX + j) * 2, j * 4 + 2
                hj.append(w(1, qi, oi))
                hm.append(((cx, cy), qi, oi))
            plan[(10, cx)] = (hj, 0, hm)
        return plan, Q14, O14

    def program_e7(self, q, ka, va, p, out, pf, cfg, named):
        import enc_fc1
        r, tcb = self.r, ttnn.cb_descriptor_from_sharded_tensor
        dev = self.dev
        helpers = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(10, 0), ttnn.CoreCoord(10, NY - 1))})
        allc = r.cores.merge(helpers)
        hnoc = {cx: dev.worker_core_from_logical_core(ttnn.CoreCoord(10, cx)) for cx in range(NX)}
        plan, Q14, O14 = self.e7_plan()
        qa, oa, ka_a, va_a = q.buffer_address(), out.buffer_address(), ka.buffer_address(), va.buffer_address()
        KT_, TB = self.mt, 1088

        def role(cx, mv, kv):
            """runtime args of kernels/e7_help.h for the moved jobs mv"""
            a = [len(mv), int(kv)]
            if kv:
                src = self.noc[(cx, cx if E7_KV == "diag" else int(E7_KV))]
                a += [src.x, src.y, ka_a + 2 * KT_ * TB, 2 * KT_ * TB, va_a + 2 * TB, KT_, 3 * TB, 5 * TB]
            for (ox, oy), qi, oi in mv:
                o = self.noc[(ox, oy)]
                a += [o.x, o.y, qa + Q14 * TB, qa + qi * TB, oa + oi * 2048, oa + O14 * 2048]
            return a

        stamp = []
        if E7_STAMP:
            assert pf is not None
            stamp = [("E7_STAMP", "1")]
        if E7 == "xfer":                                       # the base program + the helpers' reads
            cores, rt = r.cores, [(c, [self.m_rows[c.y]]) for c in r.core_list]
            defs = []
        else:
            cores = allc if E7 == "full" else r.cores
            rt = []
            for c in ttnn.corerange_to_cores(cores, None, True):
                jw, n_own, _ = plan[(c.x, c.y)]
                rt.append((c, [self.m_rows[c.y] if c.x < 10 else 0, len(jw), n_own] + jw))
            defs = [("ESD_JOBS", "1")]
        named_e7 = named + [("cb_go", CB_GO), ("cb_done", CB_DONE)]
        kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/esd_compute.cpp", core_ranges=cores, compile_time_args=[],
                                    named_compile_time_args=named_e7, defines=defs, runtime_args=rt, config=cfg)]
        # the helpers' data movement
        if E7 in ("full", "xfer"):
            hrt = []
            for cx in range(NX):
                c = ttnn.CoreCoord(10, cx)
                if cx in E7_COLS:
                    mv = [((cx, cy), (M_MAX + cy) * 2, cy * 4 + 2) for cy in range(5)] if E7 == "xfer" else plan[(10, cx)][2]
                    a = role(cx, mv, True)
                else:
                    a = [0, 0]
                if E7_STAMP:
                    d = self.noc[(cx, 0)]
                    a += [d.x, d.y, pf[0].addr + enc_fc1.SLOT + 32, qa]
                hrt.append((c, a))
            kd.append(ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/e7_help_dm.cpp", core_ranges=helpers, compile_time_args=[],
                                            named_compile_time_args=[("cb_go", CB_GO), ("cb_done", CB_DONE)],
                                            defines=stamp + ([("E7_XFER", "1")] if E7 == "xfer" else []), runtime_args=hrt,
                                            config=enc_fc1.DM()))
        # the last cores' moved jobs: processor 0 of the weight prefetch, or a kernel of their own
        lrole = {(c.x, c.y): role(c.x, plan[(c.x, c.y)][2], False) if E7 != "xfer" else [0, 0] for c in r.core_list}
        if pf is not None:
            pre, wg, tg2, t_w2, t_one2 = pf
            kd += enc_fc1.prefetch_kernels(pre, wg, tg2, t_w2, t_one2, self.noc, r, extra_defs=[("E7", "1")] + stamp, role=lrole,
                                           extra_named=[("cb_go", CB_GO), ("cb_done", CB_DONE)])
        elif E7 != "xfer":
            last = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, NY - 1), ttnn.CoreCoord(NX - 1, NY - 1))})
            kd.append(ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/e7_help_dm.cpp", core_ranges=last, compile_time_args=[],
                                            named_compile_time_args=[("cb_go", CB_GO), ("cb_done", CB_DONE)], defines=[],
                                            runtime_args=[(ttnn.CoreCoord(cx, NY - 1), lrole[(cx, NY - 1)]) for cx in range(NX)],
                                            config=enc_fc1.DM()))
        cbs = [tcb(0, q), tcb(1, ka), tcb(2, va), tcb(3, p), tcb(4, out)]
        cc = allc if E7 in ("full", "xfer") else r.cores
        for d in cbs:
            d.core_ranges = cc
        cbs += [enc_fc1._cb(CB_GO, U32, 64, 64, cc), enc_fc1._cb(CB_DONE, U32, 64, 8 * 64, cc)]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)

    def __call__(self, q, ka, va, mc, pf=None):
        """mc: memory config of the output (the residual stream's: 5 x 4 tiles per core). pf: see program()."""
        dev = self.dev
        out = ttnn.allocate_tensor_on_device(ttnn.TensorSpec([1, 1, self.rows, self.d], BF16, TILE, mc), dev)
        p = ttnn.allocate_tensor_on_device(self.p_spec, dev)
        ttnn.generic_op([q, ka, va, p, out] + ([] if pf is None else [pf[0].t, pf[1]]), self.program(q, ka, va, p, out, pf))
        ttnn.deallocate(p)
        return out


class SdpaO(SdpaK):
    """The attention and out_proj in one launch (kernels/eso_compute.cpp, eso_io.cpp, efc1_w.cpp): the attention's
    result goes row by row to all cores of its core row, and each core projects a row while it waits for the pack
    thread in the next row's attention. Returns out_proj's result.
    MEASURED, NOT USED: 128.5 us against 127.3 us for the
    attention program followed by tt-metal's out_proj; same accuracy. Kept as the record of the experiment.

        so = SdpaO(dev); so.tg = <the Q/K/V program's state tensor (enc_qkv.QkvK.begin)>
        wg = so.pack(w, bias)                  # once per layer: torch [1280, 1280] (in x out, as stored), [1280]
        o = so(q, ka, va, mem_config, wg)      # bfloat16 [1, 1, rows, d], block-sharded
    """

    def __init__(self, dev, rows=1500, d=1280, heads=20, debug=False, **kw):
        super().__init__(dev, rows, d, heads, **kw)
        import enc_qkv
        self.Q = enc_qkv
        r = self.r
        self.debug, self.tg = debug, None
        self.scr = NX * XS + SLOT + 64                          # per core: the row buffer, one weight slot
        self.scr_spec = ttnn.TensorSpec([1, r.n, 1, self.scr // 4], U32, RM, r.hs(self.scr // 4, 1))
        self.wg_spec = ttnn.TensorSpec([1, 1, NY * NX, PIECE // 4], U32, RM, ttnn.DRAM_MEMORY_CONFIG)
        self.noc = {(c.x, c.y): dev.worker_core_from_logical_core(c) for c in r.core_list}
        self.c0 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})

    def pack(self, w, bias, keep=False):
        """w: torch [1280, 1280] (rows: inputs), bias [1280]: 8-bit weights laid out as one group of the column chain
        (efc1_pack.cpp), the bias as 3 terms of 5 significant bits. keep: self.last = the stored (weights, bias)."""
        Q, dev = self.Q, self.dev
        assert tuple(w.shape) == (KT * 32, NX * CT * 32), w.shape
        b = torch.zeros(1, 1, 32, NX * CT * 32)
        rest = bias.double().reshape(-1).clone()
        for i in range(Q.NB):                                   # (the last term takes what bfloat16 holds of the rest)
            t = Q.top_bits(rest) if i < Q.NB - 1 else rest
            b[0, 0, i] = t.float()
            rest = rest - b[0, 0, i].double()
        wt = ttnn.from_torch(w.float().reshape(1, 1, KT * 32, -1).contiguous(), dtype=BFP8, layout=TILE)
        bt = ttnn.from_torch(b, dtype=BF16, layout=TILE)
        if keep:
            self.last = (ttnn.to_torch(wt).double()[0, 0], ttnn.to_torch(bt).double()[0, 0, :Q.NB].sum(0))
        wt, bt = (ttnn.to_device(t, dev, memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in (wt, bt))
        wg = ttnn.allocate_tensor_on_device(self.wg_spec, dev)
        ct = []
        for t in (wt, bt, wg):
            ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        kd = [ttnn.KernelDescriptor(
            kernel_source=f"{HERE}/kernels/efc1_pack.cpp", core_ranges=self.c0, compile_time_args=ct,
            named_compile_time_args=[("cb_buf", 0), ("slot", SLOT), ("kt", KT), ("nt", NX * CT), ("ct", CT), ("w_tile", 1088),
                                     ("b_tile", 2048), ("piece", PIECE), ("ny", NY), ("ng", 1)],
            runtime_args=[(ttnn.CoreCoord(0, 0), [wt.buffer_address(), bt.buffer_address(), wg.buffer_address()])], config=DM())]
        ttnn.generic_op([wt, bt, wg], ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[_cb(0, U32, SLOT, SLOT, self.c0)]))
        ttnn.synchronize_device(dev)
        ttnn.deallocate(wt)
        ttnn.deallocate(bt)
        return wg

    def program_o(self, q, ka, va, p, scr, out, wg):
        Q, r, lc, tcb = self.Q, self.r, self.r.cores, ttnn.cb_descriptor_from_sharded_tensor
        pad = (-scr.buffer_address()) % 64
        base = scr.buffer_address() + pad
        tg = self.tg.buffer_address()
        assert tg % 16 == 0 and out.buffer_address() % 16 == 0
        CQ, CK, CV, CP, AG, W, B0, ONE, OUT, RX, TOK = range(11)
        cbs = [tcb(CQ, q), tcb(CK, ka), tcb(CV, va), tcb(CP, p), tcb(OUT, out),
               _alias(AG, scr, pad, NX * XS, BF16, 2048), _alias(W, scr, pad + NX * XS, SLOT, BFP8, 1088),
               _alias(B0, scr, pad + NX * XS + BIAS_OFF, CT * 2048, BF16, 2048),
               _alias(ONE, self.tg, Q.TG_WORDS * 4, 2048, BF16, 2048), _cb(RX, U32, 64, 8 * 64, lc), _cb(TOK, U32, 64, 8 * 64, lc)]
        px = sorted({p_.x for p_ in self.noc.values()})
        py = sorted({p_.y for p_ in self.noc.values()})
        io_rt, w_rt = [], []
        for c in r.core_list:
            pc = self.noc[(c.x, c.y)]
            io_rt.append((c, [c.x, px[0], pc.y, px[-1], pc.y, NX, base, tg, self.m_rows[c.y]]))
            w_rt.append((c, [c.y, pc.x, py[-1], pc.x, py[0], NY, base + NX * XS, tg, c.y * NX + c.x, wg.buffer_address()]))
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True,
                                           dst_full_sync_en=False)
        named = [("cb_q", CQ), ("cb_k", CK), ("cb_v", CV), ("cb_p", CP), ("cb_out", OUT), ("cb_ag", AG), ("cb_w", W), ("cb_b0", B0),
                 ("cb_one", ONE), ("cb_rx", RX), ("cb_tok", TOK), ("m_max", M_MAX), ("kt", self.mt), ("k1", self.k1), ("exp_bc", self.bc),
                 ("fid_qk", self.fq), ("fid_pv", self.fv), ("nx", NX), ("xw", XW), ("ct", CT)]
        io_named = [("cb_rx", RX), ("cb_tok", TOK), ("xs", XS), ("row_b", XW * 2048), ("slot", SLOT), ("piece", PIECE), ("nx", NX),
                    ("ny", NY), ("ng", 1), ("ns", 1), ("t_w", Q.T_W), ("t_one", Q.T_ONE), ("t_done", Q.T_DONE), ("t_sem", Q.T_SEM),
                    ("t_dbg", Q.T_DBG), ("t_row", Q.T_ROW)]
        dbg = [("EF_DEBUG", "1")] if self.debug else []
        kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/eso_compute.cpp", core_ranges=lc, compile_time_args=[],
                                    named_compile_time_args=named, defines=[],
                                    runtime_args=[(c, [self.m_rows[c.y], c.x]) for c in r.core_list], config=cfg),
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/eso_io.cpp", core_ranges=lc, compile_time_args=[],
                                    named_compile_time_args=io_named, defines=dbg, runtime_args=io_rt, config=DM()),
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/efc1_w.cpp", core_ranges=lc,
                                    compile_time_args=list(ttnn.TensorAccessorArgs(wg).get_compile_time_args()),
                                    named_compile_time_args=io_named, defines=[("EF_WCHAIN", "1"), ("EF_RLEAD", RLEAD)] + dbg + wout_defs(), runtime_args=w_rt, config=DM1())]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)

    def __call__(self, q, ka, va, mc, wg):
        dev = self.dev
        out = ttnn.allocate_tensor_on_device(ttnn.TensorSpec([1, 1, self.rows, self.d], BF16, TILE, mc), dev)
        scr = ttnn.allocate_tensor_on_device(self.scr_spec, dev)
        p = ttnn.allocate_tensor_on_device(self.p_spec, dev)
        ttnn.generic_op([q, ka, va, wg, p, scr, out], self.program_o(q, ka, va, p, scr, out, wg))
        ttnn.deallocate(p)
        ttnn.deallocate(scr)
        return out

    def ticks(self):
        """debug=True: the io kernel's and the weight kernel's wall-clock samples of the last call, [cores, 32]"""
        Q = self.Q
        w = ttnn.to_torch(self.tg).to(torch.int64).reshape(self.r.n, Q.TG_WORDS + 512)[:, Q.T_DBG // 4:Q.T_DBG // 4 + 32] & 0xFFFFFFFF
        return w
