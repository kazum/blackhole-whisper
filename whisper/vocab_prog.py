"""The vocabulary step of the token loop as one program: logits = y @ table, argmax, token and position feedback.

tt-metal's path is four launches per token (1D matmul with the whole table streamed from DRAM over NoC 0, row-major
conversion, argmax, copy, increment: 51 us for the 9,3xx-column Japanese table, 148 us for the 34,1xx-column English
one). Here (kernels/vp_compute.cpp, vp_io.cpp, vp_rd.cpp; layout: vp_pack.cpp):
  * as much of the table as fits is resident: on the spare core column (x = 10; the decoder's arena reserves the
    address range there but nothing uses it) and, with tail > 0, in the last tail x 43,520 bytes of the arena share of
    each of the other 100 cores (the arena is made that much bigger),
  * what does not fit is streamed from DRAM by those 100 cores, 60 of them over NoC 0 and 40 over NoC 1,
  * y is read as 40 1x32 tiles (dense), every core takes the argmax of its own float32 logits and sends
    (value, column) to a collector core, which writes the token for the next step and increments the position.
Nothing but the token is written: the logits never leave the cores (except with logits=True, for the host-driven paths).

Table columns, in order: [spare column: 10 x a tile columns | other cores: 100 x tail | streamed]; a table narrower than
the resident part is padded with zero columns, which never win (n_valid). With VP_ROLE (table(ta=), role()) the grid
part is [80 layer-ring cores x tail | 20 attention cores (rows 8-9) x ta] (still grid.core_list order), every tile
the same bytes as in the uniform layout.

    vp = VocabProg(dev, arena, tail=2)             # before the first trace is captured; arena spans x = 10
    tab = vp.table(e)                              # e: torch [1280, n]; then save the arena image of this table
    vp.run(tab, tok, pos)                          # y (dense, vp.yd) -> tok (uint32 in DRAM), every element of pos + 1
    vp.run(tab, tok, pos, logits=True)             # the same and tab["lg"] = float32 logits in DRAM
    vp.ts_info(tab, cfg)                           # timestamp mode (sram_whisper.py TS_RULES): once per table
    vp.run(tab, tok, pos, ts=state)                # Whisper's timestamp rules applied on the card (kernel define VP_TSR,
                                                   # ts_rules.py, docs/TIMESTAMP_RULES.md); state: uint32 [1, 16] in DRAM
"""
import math
import os
import torch
import ttnn
import sram_decoder as S

HERE = os.path.dirname(os.path.abspath(__file__))
BF16, BFP8, U32, F32, TILE, RM = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.uint32, ttnn.float32, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
KT, BLK, TILE8 = 40, 8, 1088
COL_BYTES = KT * TILE8                 # one resident tile column: 43,520 B
PIECE_TILES = 12                       # streamed piece: at most this many tiles (one NoC packet, 4 pieces buffered)
ATT_Y0 = 8                             # grid rows ATT_Y0.. = the decoder's attention cores (rows 8-9)
ROLE_TA, ROLE_SA = 5, 4                # VP_ROLE layout: resident / streamed tile columns per attention core (see role())
ROLE2_TR = 3                           # VP_ROLE=2: resident tile columns per layer-ring core when the rings leave room
ROLE2_EN = (5, None)                   #   (DL_BIAS5): (ta, sa) for a table that needs streaming (English)
# and for one that fits (Japanese, 292 tile columns): VP_ROLE2_JA=1 -> 2 per attention core, everything resident
# (spare column 2 each by table()'s default: vp_test.py ja 11.1 -> 7.7 - 7.9 us); 0 -> the uniform layout as before
ROLE2_JA = (2, None) if os.environ.get("VP_ROLE2_JA", "1") == "1" else None
A_FAST = 5                             # spare-column share of a table that needs little streaming (see table())
DBG_WORDS = 16 + 32 * 32
# VP_REC (NoC ordering audit, 2026-12-13): the cores' (key, column) records reach the collector as a write followed by
# an atomic increment of its counter, which the documentation says can race (the increment can land before the
# record's bytes; vp_io.cpp). 1: the increment is sent only after the record's write is acknowledged; 2: no counter -
# the record carries its own tag in the same 16-byte unit, the collector waits for each record's tag and clears it.
# 0 = as before. Default 1 (+0.1 us per token; 2 +0.3).
VP_REC = os.environ.get("VP_REC", "1")       # (earlier default: 0)
# VP_CFG_PAD=<bytes> (multiple of 16; default 1088, 0 = off = as before; LAUNCH_FIX=0: 0): that many bytes of
# common runtime arguments that no kernel reads, on every vp_compute kernel: they only enlarge the vocabulary program's
# non-binary kernel config and so move where tt-metal's trace allocator places the next programs in the 70,704-byte
# kernel-config ring (see fused.py DL_CFG_PAD). Without it the two-step loop trace (TRACE_STEPS=2) has two launches
# in its second step (layers 1 and 3) whose binaries overwrite the program just before them (layers 0 and 2), so each
# waits for that program to end before its binaries are written: about 3.1 us each, 3.4 us per token (dispatcher
# stamps). The one-step trace is not affected. Measured window (gapx.py, k1/k2 = 1/2-step trace, DL_CFG_PAD=1:640,
# kernels of 2026-12-13): ja 832 .. 1344 free (768 and 1408 wait), en 768 .. 1344 free (704 and 1408 wait):
#   pad    0      768    832    896    960    1024   1088   1152   1216   1280   1344   1408   1536
#   ja k2  142.8  142.9  139.3  139.3  139.7  139.4  139.4  139.6  139.4  139.3  139.3  142.8  142.8
#   en k2  176.8  173.4   -      -      -     173.3   -     173.4   -     173.3  173.3  176.7  176.8
# k1 unchanged (ja 142.6 - 143.1, en 176.5 - 176.9) at every pad. With 1152, DL_CFG_PAD 0 .. 1:768 keep k2 free (1:1024
# waits). Re-measure the window whenever a dl_* / da_* / vp_* kernel changes size.
VP_CFG_PAD = int(os.environ.get("VP_CFG_PAD", "1088" if os.environ.get("LAUNCH_FIX", "1") != "0" else "0"))
# VP_TS_CFG_PAD: the same for the timestamp-mode programs (run(ts=)), whose vp_io binaries are bigger: their traces
# (sram_whisper.py TS_RULES=card) have their own kernel-config ring layout. Default = VP_CFG_PAD. Measured
# (ja, us per token of the timestamp-mode loop, 2026-12-14): pad 0: 148.8, 832 / 1088 / 1344: 145.3, 1600 / 2112: 148.8.
VP_TS_CFG_PAD = int(os.environ.get("VP_TS_CFG_PAD", str(VP_CFG_PAD)))
assert VP_REC in ("0", "1", "2"), VP_REC


def tail_bytes(tail):
    """Bytes to add to the arena for `tail` resident tile columns per core (the arena is made of 2,048-B rows)."""
    return -(-tail * COL_BYTES // 2048) * 2048


def kp_of(nstr):
    """Inner tiles per streamed piece: the largest divisor of 40 with an even number of pieces of <= PIECE_TILES."""
    return max(d for d in (1, 2, 4, 5, 10, 20) if d * nstr <= max(PIECE_TILES, nstr))


def _cb(index, dtype, page, total, cores, tile=None):
    fd = ttnn.CBFormatDescriptor(index, dtype, page, ttnn.TileDescriptor(*tile)) if tile else \
        ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
    return ttnn.CBDescriptor(total_size=total, core_ranges=cores, format_descriptors=[fd])


def _dm(p):
    return ttnn.DataMovementConfigDescriptor(
        processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[p],
        noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[p], noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)


def _set(cl):
    return ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in cl})


class VocabProg:
    # TOK_RD=poll (sram_whisper.py): tokrd = a uint32 [1, 1] DRAM word (the host's generation); the collector also writes
    # a 16-byte record [table column, position, generation, tag] to slot (position & 15) of a ring in its own L1
    # (RING_OFS into its state area), which the host polls. tokts (debug): a second ring with the collector's clock.
    tokrd, tokts = None, False
    RING_OFS = 2048

    def ring(self):
        """(NoC x, y, L1 address) of the collector's token ring (TOK_RD=poll)."""
        cn = self.dev.worker_core_from_logical_core(self.col.core_list[0])
        return cn.x, cn.y, self.st.buffer_address() + self.RING_OFS

    def __init__(self, dev, arena, *, tail=0, fidelity=ttnn.MathFidelity.HiFi3, y_rep=8, debug=False, rd_noc="rows6"):
        """tail: tile columns resident on each core of the 10 x 10 grid, in the last tail * 43,520 B of its arena share
        (nothing else may be there). rd_noc: which NoC the streaming cores read over - rowsN / colsN (rows y < N or
        columns x < N of the grid on NoC 0, the rest on NoC 1; N = 5 if left out), mix (checkerboard: slow to launch),
        0 or 1. NoC 1 carries less DRAM traffic than NoC 0 (235 against 380 GB/s alone), so it gets 4 rows of 10: 55.3 us
        for the English table against 57.6 (cols) and 60.4 (rows) with even halves."""
        from sram_fused import raw_area
        g = dev.compute_with_storage_grid_size()
        self.dev, self.arena, self.tail = dev, arena, tail
        self.fid, self.y_rep, self.debug, self.rd_noc = fidelity, y_rep, debug, rd_noc
        self.keep_w = debug                                      # tab["w"]: the host copy of the table, for stored()
        dg = dev.dram_grid_size()
        self.banks = dg.x * dg.y                                 # DRAM banks (8 on Blackhole)
        self.col = S.Ring(dev, 1, g.y, g.x - 1, 0, arena)
        self.grid = S.Ring(dev, g.x - 1, g.y, 0, 0, arena)
        # VP_ROLE (table(ta=)): the attention cores (grid rows >= ATT_Y0, the decoder's 5th ring) have free arena below
        # the tail and can hold more resident columns than the layer rings' cores
        self.rring = S.Ring(dev, g.x - 1, ATT_Y0, 0, 0, arena)
        self.att = S.Ring(dev, g.x - 1, g.y - ATT_Y0, 0, ATT_Y0, arena)
        self.full = S.Ring(dev, g.x, g.y, 0, 0)
        self.st = raw_area(self.col, 4096)                       # collector: counter, records (zero in every arena image)
        self.cur0 = self.col.cursor
        self.tail0 = arena.size - tail * COL_BYTES
        self.cap = (arena.size - self.cur0) // COL_BYTES         # tile columns one core of the spare column can hold
        self.yd = ttnn.allocate_tensor_on_device(ttnn.TensorSpec([1, 1, y_rep, KT * 32], BF16, RM, ttnn.DRAM_MEMORY_CONFIG), dev)
        self.dbg = ttnn.allocate_tensor_on_device(
            ttnn.TensorSpec([1, self.full.n, 1, DBG_WORDS], U32, RM, self.full.hs(DBG_WORDS, 1)), dev) if debug else None

    # ---- once per table
    def att_first(self, ta):
        """Arena offset of the first resident column on an attention core holding ta of them (VP_ROLE)."""
        return self.arena.size - ta * COL_BYTES

    def ring_first(self, tr):
        """Arena offset of the first resident column on a layer-ring core (rows < ATT_Y0) holding tr of them (VP_ROLE=2;
        tr = tail: tail0)."""
        return self.arena.size - tr * COL_BYTES

    def res_of(self, tab):
        """{(x, y): (first table tile column, resident tile columns)} of every grid core (empty without a tail).
        Table order of the grid's resident part: grid.core_list order (row major), so the layer rings' cores
        (rows < ATT_Y0, `tail` each) come before the attention cores (`ta` each)."""
        out, t0 = {}, tab["a_t"]
        if not self.tail:
            return out
        for c in self.grid.core_list:
            nr = tab["ta"] if c.y >= ATT_Y0 else tab["tr"]
            out[(c.x, c.y)] = (t0, nr)
            t0 += nr
        assert t0 == tab["a_t"] + tab["b_t"]
        return out

    def role(self, n, ring_end=None):
        """VP_ROLE: (ta, sa, tr) for a table of n columns. 1: ROLE_TA resident and ROLE_SA streamed tile columns on
        each attention core - when the uniform layout would stream more than one tile column per grid core (English:
        557; vp_test.py en: 55.0 -> 49.4 us per launch), else (None, None, None) = the uniform layout (Japanese: 39
        streamed, nothing to gain). VP_ROLE=0: always the uniform layout (as before).
        VP_ROLE=2 (default): as 1, but ROLE2_TR resident tile columns on the layer rings' cores (rows < ATT_Y0) when
        their allocations end at or below ring_first(ROLE2_TR) (ring_end: the highest ring cursor there; DL_BIAS5 makes
        the room) - then ROLE2_EN / ROLE2_JA; otherwise VP_ROLE=1's choice."""
        nt = -(-n // 32)
        mode = os.environ.get("VP_ROLE", "2")
        assert mode in ("0", "1", "2"), mode
        if mode == "0" or not self.tail:
            return None, None, None
        big = nt - self.cap * self.col.n - self.tail * self.grid.n > self.grid.n
        if mode == "2" and ring_end is not None and ROLE2_TR > self.tail and ring_end <= self.ring_first(ROLE2_TR):
            r = ROLE2_EN if big else ROLE2_JA
            if r is not None:
                return r[0], r[1], ROLE2_TR
        return (ROLE_TA, ROLE_SA, None) if big else (None, None, None)

    def table(self, e, a=None, ta=None, sa=None, tr=None):
        """e: torch [1280, n] (any n; the columns from n on are padding). a: tile columns per core of the spare column.
        Default: what is left after the tail, at most what fits - but only A_FAST when the rest is then at most one
        streamed tile column per grid core (one DRAM round trip, done while the spare column still multiplies: for the
        9,2xx-column Japanese table 11.1 us with a = 5 against 14.9 us with a = 8 and everything resident at 9).
        ta (VP_ROLE): resident tile columns on each attention core (grid rows >= ATT_Y0), in the last ta * 43,520 B of
        its arena share (default: tail, i.e. the uniform layout); sa: streamed tile columns per attention core (default:
        the streamed part spread evenly over all grid cores, as without ta). tr (VP_ROLE=2): resident tile columns on
        each layer-ring core (rows < ATT_Y0) from ring_first(tr) (default: tail, at tail0); the caller makes sure the
        rings leave that room.
        The resident parts are written at the same arena bytes for every table: the caller keeps one arena image per
        table."""
        dev, col, grid = self.dev, self.col, self.grid
        n_valid = e.shape[1]
        nt = -(-n_valid // 32)
        assert e.shape[0] == KT * 32
        ta = self.tail if ta is None else int(ta)
        tr = self.tail if tr is None else int(tr)
        role = ta != self.tail or tr != self.tail
        assert not role or (self.tail and ta >= 1 and tr >= 1 and self.att_first(ta) >= 0
                            and self.ring_first(tr) >= 0), (self.tail, ta, tr)
        b_t = tr * self.rring.n + ta * self.att.n
        if a is None:
            rest = max(nt - b_t, 0)
            a = min(self.cap, -(-rest // col.n))
            if rest - A_FAST * col.n <= grid.n:
                a = min(a, A_FAST)
        a = max(1, min(a, self.cap))
        a_t = a * col.n
        s_t = max(0, nt - a_t - b_t)
        w = torch.zeros(KT * 32, (a_t + b_t + s_t) * 32)
        w[:, :n_valid] = e.float()
        col.cursor, grid.cursor = self.cur0, self.tail0
        wr = col.weight(w[:, :a_t * 32].contiguous())
        wta = None
        if not role:
            wt = grid.weight(w[:, a_t * 32:(a_t + b_t) * 32].contiguous()) if b_t else None
        else:
            # two views: `tr` columns on the layer rings' cores from ring_first(tr) (tr = tail: at tail0, as without ta),
            # `ta` on the attention cores
            b_r = tr * self.rring.n
            self.rring.cursor, self.att.cursor = self.ring_first(tr), self.att_first(ta)
            wt = self.rring.weight(w[:, a_t * 32:(a_t + b_r) * 32].contiguous())
            wta = self.att.weight(w[:, (a_t + b_r) * 32:(a_t + b_t) * 32].contiguous())
            assert self.rring.cursor == self.arena.size and self.att.cursor == self.arena.size
        plan, pages, kp, act = [], None, KT, 0                   # plan: (core, first table tile column, nstr, first page)
        if s_t:
            if sa is None:
                base, extra = divmod(s_t, grid.n)
                ns = [base + (i < extra) for i in range(min(grid.n, s_t))]
            else:                                                # sa per attention core, the rest evenly on the others
                isatt = [c.y >= ATT_Y0 for c in grid.core_list]
                sa = min(int(sa), s_t // self.att.n)
                base, extra = divmod(s_t - sa * self.att.n, self.rring.n)
                ns, k = [], 0
                for f in isatt:                          # (the extra ones on the first rows: they finish first)
                    ns.append(sa if f else base + (k < extra))
                    k += not f
            nmax = max(ns)
            assert nmax <= BLK, f"{nmax} tile columns to stream on one core > {BLK}"
            kp = kp_of(nmax)                                     # one piece length for all cores
            # piece p of core i = page p * act + i, with act coprime to the number of DRAM banks (pages go round-robin
            # over them): then the cores reading their p-th piece spread over all banks, and so does every core over
            # time. With act = 100 and 8 banks a core alternates between two of them, and the banks were loaded
            # unevenly: the busy cores needed 52 us for what the others had in 42.
            colt = a_t + b_t
            for c, n in zip(grid.core_list, ns):
                if n:
                    plan.append((c, colt, n, len(plan)))
                    colt += n
            assert colt == a_t + b_t + s_t
            act = len(plan)
            while math.gcd(act, self.banks) != 1:
                act += 1
            src = ttnn.from_torch(w[:, (a_t + b_t) * 32:].reshape(1, 1, KT * 32, s_t * 32).contiguous(), dtype=BFP8, layout=TILE,
                                  device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            page_bytes = kp * nmax * TILE8
            pages = ttnn.allocate_tensor_on_device(
                ttnn.TensorSpec([1, 1, act * (KT // kp), page_bytes // 4], U32, RM, ttnn.DRAM_MEMORY_CONFIG), dev)
            cl = _set([p[0] for p in plan])
            ct = list(ttnn.TensorAccessorArgs(src).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(pages).get_compile_time_args())
            kd = [ttnn.KernelDescriptor(
                kernel_source=f"{HERE}/kernels/vp_pack.cpp", core_ranges=cl, compile_time_args=ct,
                named_compile_time_args=[("cb_buf", 0)],
                runtime_args=[(c, [t0 - a_t - b_t, n, kp, pg, act, s_t, src.buffer_address(), pages.buffer_address()])
                              for c, t0, n, pg in plan], config=_dm(0))]
            ttnn.generic_op([src, pages], ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[_cb(0, U32, page_bytes, page_bytes, cl)]))
            ttnn.synchronize_device(dev)
            ttnn.deallocate(src)
        lg = ttnn.allocate_tensor_on_device(ttnn.TensorSpec([1, 1, 1, w.shape[1]], F32, RM, ttnn.DRAM_MEMORY_CONFIG), dev)
        return dict(n=w.shape[1], n_valid=n_valid, a=a, a_t=a_t, b_t=b_t, s_t=s_t, plan=plan, act=act, kp=kp, wr=wr, wt=wt,
                    ta=ta, tr=tr, wta=wta, pages=pages, lg=lg, w=w if self.keep_w else None, prog={})

    def col_ranges(self, tab):
        """Per core of the program (index = the kernels' idx: spare column, then the grid cores that take part): the
        table columns it scans, [(c0, c1), ...] in scan order (resident part, then streamed part). ts_rules.vp_layout
        computes the same without a device (ts_test.py shadow checks that they agree)."""
        a, plan = tab["a"], tab["plan"]
        gl = list(self.grid.core_list) if self.tail else [p[0] for p in plan]
        out = [[(i * a * 32, (i + 1) * a * 32)] for i in range(len(self.col.core_list))]
        res = self.res_of(tab)
        first = {(p[0].x, p[0].y): (p[1], p[2]) for p in plan}
        for c in gl:
            r = []
            t0, nr = res.get((c.x, c.y), (tab["a_t"], 0))
            if nr:
                r.append((t0 * 32, (t0 + nr) * 32))
            if (c.x, c.y) in first:
                f, n = first[(c.x, c.y)]
                r.append((f * 32, (f + n) * 32))
            out.append(r)
        return out

    def ts_info(self, tab, cfg):
        """Timestamp mode for this table: cfg = ts_rules.Cfg (table indices of <|endoftext|>, <|notimestamps|>, <|0.00|>).
        Stores the kernel's named compile-time args in tab["tsi"]: the class ranges and the cores that can hold
        timestamp columns [c0, c1) (the collector sums only their records)."""
        import ts_rules
        assert cfg.tse <= tab["n_valid"] and cfg.tse < 1 << 16, (cfg.tse, tab["n_valid"])
        c0, c1 = ts_rules.ts_hull(self.col_ranges(tab), cfg)
        assert c1 > c0, "no core holds a timestamp column"
        tab["tsi"] = dict(eos=cfg.eos, nots=cfg.nots, ts0=cfg.ts0, tse=cfg.tse, c0=c0, c1=c1)
        return tab["tsi"]

    def program(self, tab, tok, pos, logits, hist=None, ts=None):
        """tok: uint32 [1,1] in DRAM (written), pos: int32 [n] in DRAM (every element incremented). hist: uint32 [2, 16]
        row major in DRAM or None: the token also goes to row (position & 1) (kernel define VP_HIST). ts: the timestamp
        rules' state, uint32 [1, 16] in DRAM, or None (kernel define VP_TSR; needs ts_info(tab) first)."""
        dev, col, grid = self.dev, self.col, self.grid
        Y, WR, WS, OUT, TX, RES = range(6)
        a, plan, pages, kp, tail = tab["a"], tab["plan"], tab["pages"], tab["kp"], self.tail
        noc = lambda c: dev.worker_core_from_logical_core(c)
        gl = list(grid.core_list) if tail else [p[0] for p in plan]      # grid cores that take part
        cores = list(col.core_list) + gl
        where = {(c.x, c.y): i for i, c in enumerate(cores)}
        nstr = {(p[0].x, p[0].y): p[2] for p in plan}
        cn = noc(col.core_list[0])                               # the collector
        allc = _set(cores)
        cbs = [_cb(Y, BF16, 64, KT * 64, allc, tile=(1, 32)), _cb(OUT, F32, 128, 32 * 128, allc, tile=(1, 32)),
               _cb(TX, U32, 64, 4 * 64, allc), _cb(RES, U32, 64, 256 if ts is None else 512, allc),
               ttnn.cb_descriptor_from_sharded_tensor(WR, tab["wr"])]
        if tail:
            cbs.append(ttnn.cb_descriptor_from_sharded_tensor(WR, tab["wt"]))
        if tab["wta"] is not None:                               # VP_ROLE: the attention cores' wider resident part
            cbs.append(ttnn.cb_descriptor_from_sharded_tensor(WR, tab["wta"]))
        for n in sorted({p[2] for p in plan}):                   # four pieces; a piece never wraps
            cbs.append(_cb(WS, BFP8, TILE8, 4 * kp * n * TILE8, _set([p[0] for p in plan if p[2] == n])))
        dbg = [self.dbg.buffer_address()] if self.debug else []
        ddef = ([("VP_DEBUG", "1")] if self.debug else []) + ([("VP_LOGITS", "1")] if logits else []) + \
               ([("VP_HIST", "1")] if hist is not None else []) + \
               ([("VP_TOKRD", "1")] if self.tokrd is not None else []) + ([("VP_TOKTS", "1")] if self.tokts else []) + \
               ([("VP_REC", VP_REC)] if VP_REC != "0" else []) + ([("VP_TSR", "1")] if ts is not None else [])
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, math_approx_mode=False, fp32_dest_acc_en=True,
                                           dst_full_sync_en=True)
        named = [("cb_y", Y), ("cb_wr", WR), ("cb_ws", WS), ("cb_out", OUT), ("cb_tx", TX)]
        io_named = [("cb_y", Y), ("cb_out", OUT), ("cb_tx", TX), ("cb_res", RES), ("n_cores", len(cores)),
                    ("y_rep", self.y_rep), ("n_pos", pos.shape[-1]), ("n_valid", tab["n_valid"])]
        if ts is not None:
            t = tab["tsi"]
            io_named += [("ts_eos", t["eos"]), ("ts_nots", t["nots"]), ("ts_ts0", t["ts0"]), ("ts_tse", t["tse"]),
                         ("ts_c0", t["c0"]), ("ts_c1", t["c1"])]
        tsx = (ts,) if ts is not None else ()
        io_ct = []
        gen = (self.tokrd,) if self.tokrd is not None else ()
        assert not gen or (len(cores) * 16 + 64 <= self.RING_OFS and self.st.buffer_address() % 16 == 0)
        for t in (self.yd, tok, pos) + ((tab["lg"],) if logits else ()) + ((hist,) if hist is not None else ()) + gen + tsx:
            io_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        st = self.st.buffer_address()
        tail_args = [self.yd.buffer_address(), tok.buffer_address(), pos.buffer_address()] + \
                    ([tab["lg"].buffer_address()] if logits else []) + ([hist.buffer_address()] if hist is not None else []) + \
                    [t.buffer_address() for t in gen + tsx] + dbg
        io_rt = lambda c, br, nr, bs, ns: (c, [where[(c.x, c.y)], cn.x, cn.y, st, br * 32, nr, bs * 32, ns] + tail_args)
        src = lambda name: f"{HERE}/kernels/{name}.cpp"
        kd = [ttnn.KernelDescriptor(kernel_source=src("vp_compute"), core_ranges=col.cores, compile_time_args=[],
                                    named_compile_time_args=named, defines=[("VP_RES", "1")],
                                    runtime_args=[(c, [a, 0, 0]) for c in col.core_list], config=cfg),
              ttnn.KernelDescriptor(kernel_source=src("vp_io"), core_ranges=_set(col.core_list[:1]), compile_time_args=io_ct,
                                    named_compile_time_args=io_named, defines=ddef + [("VP_COLLECT", "1")],
                                    runtime_args=[io_rt(col.core_list[0], 0, a, 0, 0)], config=_dm(0)),
              ttnn.KernelDescriptor(kernel_source=src("vp_io"), core_ranges=_set(col.core_list[1:]), compile_time_args=io_ct,
                                    named_compile_time_args=io_named, defines=ddef,
                                    runtime_args=[io_rt(c, i * a, a, 0, 0) for i, c in enumerate(col.core_list) if i],
                                    config=_dm(0))]
        if gl:
            res = self.res_of(tab)                               # (first resident tile column, how many) per grid core
            r_of = lambda c: res.get((c.x, c.y), (tab["a_t"], 0))
            first = {(p[0].x, p[0].y): p[1] for p in plan}
            g_rt = lambda c: io_rt(c, r_of(c)[0], r_of(c)[1], first.get((c.x, c.y), 0), nstr.get((c.x, c.y), 0))
            kd.append(ttnn.KernelDescriptor(
                kernel_source=src("vp_compute"), core_ranges=_set(gl), compile_time_args=[], named_compile_time_args=named,
                defines=([("VP_RES", "1")] if tail else []) + ([("VP_STREAM", "1")] if plan else []),
                runtime_args=[(c, [r_of(c)[1], nstr.get((c.x, c.y), 0), kp]) for c in gl], config=cfg))
            # the processor / NoC that streams on core c; the other one does the control
            cut = int(self.rd_noc[4:] or grid.gx // 2) if self.rd_noc[:4] in ("cols", "rows") else 0   # cols6: x < 6 on NoC 0
            rd = {"mix": lambda c: (c.x + c.y) % 2, "rows": lambda c: int(c.y >= cut),
                  "cols": lambda c: int(c.x >= cut)}.get(self.rd_noc[:4], lambda c: int(self.rd_noc))
            for p in (0, 1):
                grp = [c for c in gl if rd(c) == p]
                if not grp:
                    continue
                kd.append(ttnn.KernelDescriptor(
                    kernel_source=src("vp_io"), core_ranges=_set(grp), compile_time_args=io_ct, named_compile_time_args=io_named,
                    defines=ddef, runtime_args=[g_rt(c) for c in grp], config=_dm(1 - p)))
                sgrp = [q for q in plan if rd(q[0]) == p]
                if sgrp:
                    kd.append(ttnn.KernelDescriptor(
                        kernel_source=src("vp_rd"), core_ranges=_set([q[0] for q in sgrp]),
                        compile_time_args=list(ttnn.TensorAccessorArgs(pages).get_compile_time_args()),
                        named_compile_time_args=[("cb_ws", WS)], defines=[("VP_DEBUG", "1")] if self.debug else [],
                        runtime_args=[(c, [pg, tab["act"], KT // kp, kp * n, pages.buffer_address()] + dbg) for c, _, n, pg in sgrp],
                        config=_dm(p)))
        pad = VP_CFG_PAD if ts is None else VP_TS_CFG_PAD
        if pad:
            for k in kd:
                if k.kernel_source.endswith("/vp_compute.cpp"):
                    k.common_runtime_args = [0] * (pad // 4)
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)

    # ---- per token
    def run(self, tab, tok, pos, logits=False, hist=None, ts=None):
        key = (tok.buffer_address(), pos.buffer_address(), bool(logits), None if hist is None else hist.buffer_address())
        if ts is not None:                                       # (timestamp mode: its own programs)
            key += (ts.buffer_address(),)
        if key not in tab["prog"]:
            tab["prog"][key] = self.program(tab, tok, pos, bool(logits), hist, ts)
        ttnn.generic_op([self.yd, self.st, tab["lg"] if logits else tok], tab["prog"][key])

    # ---- debug
    def set_y(self, y):
        """Host: the dense final vector (torch [1280]) into every copy of yd. Returns the values as stored."""
        host = ttnn.from_torch(y.float().reshape(1, 1, 1, KT * 32).expand(1, 1, self.y_rep, KT * 32).contiguous(), dtype=BF16, layout=RM)
        ttnn.copy_host_to_device_tensor(host, self.yd)
        return ttnn.to_torch(host).float()[0, 0, 0]

    def stored(self, tab):
        """The table as the cores hold it (8-bit rounding per part), torch float64 [1280, n]."""
        q8 = lambda w: ttnn.to_torch(ttnn.from_torch(w.reshape(1, 1, KT * 32, -1).contiguous(), dtype=BFP8, layout=TILE)).double()[0, 0]
        cut = [0, tab["a_t"] * 32, (tab["a_t"] + tab["b_t"]) * 32, tab["n"]]
        return torch.cat([q8(tab["w"][:, i:j]) for i, j in zip(cut, cut[1:]) if j > i], 1)

    def debug_read(self, tab):
        """debug=True: (logits [n] float32 as the cores computed them, ticks [cores, 16]) of the last run."""
        import numpy as np
        w = (ttnn.to_torch(self.dbg).to(torch.int64).reshape(self.full.n, DBG_WORDS) & 0xFFFFFFFF).numpy().astype("<u4")
        row = {(c.x, c.y): i for i, c in enumerate(self.full.core_list)}
        f = lambda c, t0, nt: np.frombuffer(w[row[(c.x, c.y)], 16 + t0 * 32:16 + (t0 + nt) * 32].tobytes(), dtype="<f4")
        lg = np.zeros(tab["n"], dtype=np.float32)
        a, tail = tab["a"], self.tail
        for i, c in enumerate(self.col.core_list):
            lg[i * a * 32:(i + 1) * a * 32] = f(c, 0, a)
        res = self.res_of(tab)
        for c in self.grid.core_list if tail else ():
            t0, nr = res[(c.x, c.y)]
            lg[t0 * 32:(t0 + nr) * 32] = f(c, 0, nr)
        for c, t0, n, _ in tab["plan"]:
            lg[t0 * 32:(t0 + n) * 32] = f(c, res.get((c.x, c.y), (0, 0))[1], n)
        cores = list(self.col.core_list) + (list(self.grid.core_list) if tail else [p[0] for p in tab["plan"]])
        return torch.from_numpy(lg), w[[row[(c.x, c.y)] for c in cores], :16].astype(np.int64)
