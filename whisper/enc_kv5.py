"""Cross-attention K/V, kv_mode "v5" (EncPipe, ENC_KV=v5): ONE program of ours between the stock fused K/V linear and
the DRAM results, replacing v4's head op (nlp_create_qkv_heads with a dummy query, keys transposed), the values'
where(mask) and both typecasts.

The linear's output f [1, 1, 1536, 2560] (bfloat16 tiles, L1 interleaved, 48 x 80 tiles) is read tile by tile;
K tiles (columns 0..39) are transposed by the unpacker (as tt-metal's transpose_k_heads kernel does), V tiles
(columns 40..79) are copied, V's rows >= 1500 (the padded frames, which hold the bias) are cleared in L1 before the
unpack (where(mask, v, 0) of v4); every tile is packed to bfloat8_b by the packer (ttnn.typecast bfloat16 ->
bfloat8_b is the same unpack / data copy / pack, no SFPU work). Results: keys [1, 20, 64, 1536], values
[1, 20, 1536, 64], bfloat8_b tiles, DRAM interleaved - the tensors v4's typecasts return.
kernels/kv5_rd.cpp (processor 0, NoC 0), kv5_compute.cpp, kv5_wr.cpp (processor 1, NoC 1). Core i of N takes the
tiles i, i + N, i + 2N, ... of f.
"""
import os
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
# KV_WOUT=1 (default): the writer hands a batch of its ring back when the NIU has read the tiles out of L1 (the outgoing
# counter of the writes' transaction id, kernels/noc_out.h) instead of after noc_async_writes_flushed(), whose counter
# the NoC documentation increments before those reads are complete. KV_WOUT=0: as before (no define).
KV_WOUT = os.environ.get("KV_WOUT", "1") == "1"
BF16, BFP8 = ttnn.bfloat16, ttnn.bfloat8_b


def _cb(index, dtype, page, total, cores):
    return ttnn.CBDescriptor(total_size=total, core_ranges=cores,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])


class KV5:
    def __init__(self, dev, s_enc=1500, s_pad=1536, heads=20, d=64, out=BFP8):
        """out: bfloat8_b = the DRAM results (v5); bfloat16 = L1 tensors for the stock typecasts (v5t: keys transposed,
        values cleared, nothing rounded - what v4's head op and where() give)"""
        self.dev, self.out = dev, out
        self.s_enc, self.s_pad, self.h, self.d = s_enc, s_pad, heads, d
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        self.cs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
        self.blk = int(os.environ.get("KV5_BLK", "8"))       # tiles per reader / writer batch
        self.cap = int(os.environ.get("KV5_CAP", "16"))      # tiles per ring (a multiple of blk)
        self.dblk = int(os.environ.get("KV5_DBLK", "4"))     # tiles per DEST acquisition
        self.fp32 = os.environ.get("KV5_FP32", "0") != "0"   # DEST in 32-bit mode (same bits either way, measured)
        self.precise = os.environ.get("KV5_PRECISE", "1") != "0"   # bfp8_pack_precise: rounded packing from a Float16_b source, as ttnn.typecast (0: truncation from a Bfp8 source, ~11% of the values differ)
        assert self.cap % self.blk == 0 and self.dblk <= 8
        mem = ttnn.DRAM_MEMORY_CONFIG if out == BFP8 else ttnn.L1_MEMORY_CONFIG
        self.page = 1088 if out == BFP8 else 2048
        self.k_spec = ttnn.TensorSpec([1, heads, d, s_pad], out, ttnn.TILE_LAYOUT, mem)
        self.v_spec = ttnn.TensorSpec([1, heads, s_pad, d], out, ttnn.TILE_LAYOUT, mem)
        self.progs = {}

    def program(self, f, yk, yv):
        N = len(self.cores)
        rt_, cw = self.s_pad // 32, 2 * self.h * self.d // 32
        nt = rt_ * cw
        assert list(f.shape)[-2:] == [self.s_pad, 2 * self.h * self.d] and f.dtype == BF16 and f.layout == ttnn.TILE_LAYOUT
        assert f.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        rd_rt, cp_rt, wr_rt = [], [], []
        for i, c in enumerate(self.cores):
            ps = list(range(i, nt, N))
            nk = sum(1 for p in ps if p % cw < cw // 2)
            rd_rt.append((c, [i, f.buffer_address()]))
            cp_rt.append((c, [nk, len(ps) - nk]))
            wr_rt.append((c, [i, yk.buffer_address(), yv.buffer_address()]))
        common = [("n", N), ("nt", nt), ("cw", cw), ("blk", self.blk)]
        dm = lambda p: ttnn.DataMovementConfigDescriptor(
            processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[p],
            noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[p], noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                           fp32_dest_acc_en=self.fp32, dst_full_sync_en=False,
                                           bfp8_pack_precise=self.precise)
        IN, OUT = 0, 1
        kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/kv5_rd.cpp", core_ranges=self.cs,
                                    compile_time_args=list(ttnn.TensorAccessorArgs(f).get_compile_time_args()),
                                    named_compile_time_args=[("cb_in", IN), ("s_enc", self.s_enc)] + common,
                                    runtime_args=rd_rt, config=dm(0)),
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/kv5_compute.cpp", core_ranges=self.cs, compile_time_args=[],
                                    named_compile_time_args=[("cb_in", IN), ("cb_out", OUT), ("dblk", self.dblk), ("cap", self.cap)],
                                    runtime_args=cp_rt, config=cfg),
              ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/kv5_wr.cpp", core_ranges=self.cs,
                                    compile_time_args=list(ttnn.TensorAccessorArgs(yk).get_compile_time_args())
                                    + list(ttnn.TensorAccessorArgs(yv).get_compile_time_args()),
                                    named_compile_time_args=[("cb_out", OUT), ("rt", rt_), ("page", self.page)] + common,
                                    defines=[("KV_WOUT", "1")] if KV_WOUT else [],
                                    runtime_args=wr_rt, config=dm(1))]
        cbs = [_cb(IN, BF16, 2048, self.cap * 2048, self.cs), _cb(OUT, self.out, self.page, self.cap * self.page, self.cs)]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)

    def __call__(self, f, yk=None, yv=None):
        """f: the fused K/V linear's output [1, 1, 1536, 2560] -> (keys, values) as v4's two typecasts return them"""
        yk = yk if yk is not None else ttnn.allocate_tensor_on_device(self.k_spec, self.dev)
        yv = yv if yv is not None else ttnn.allocate_tensor_on_device(self.v_spec, self.dev)
        key = (f.buffer_address(), yk.buffer_address(), yv.buffer_address())
        if key not in self.progs:
            self.progs[key] = self.program(f, yk, yv)
        ttnn.generic_op([f, yk, yv], self.progs[key])
        return yk, yv
