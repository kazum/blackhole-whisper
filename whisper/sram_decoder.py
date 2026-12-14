"""Whisper decoder layer with the weights resident in each core's SRAM (Blackhole), built from stock ttnn programs.

Layout: one layer = a ring of 20 cores. Every activation is a vector width-sharded over the ring, so core h owns
dims [64h, 64h+64) = head h. Each matmul is tt-metal's gather_in0 program: every core gathers the whole vector
from the ring and multiplies it by its own column slice of the 8-bit weights, which never leave that core's SRAM.
The same bytes seen as a height-sharded [1, 20, 1, 64] tensor (an SRAM tensor view, zero cost) are "20 users x 1
head" for paged_update_cache / SDPA-decode, so attention runs one head per core with no movement op.

Algebra used to remove ops (exact):
  * layer-norm gamma/beta are folded into the following matmul (rows scaled by gamma, beta @ W added to the bias);
  * biases on the residual path (out_proj, fc2) are never added: the stream is kept as s = x - c with c the running
    sum of those constant biases, and layer_norm(s, residual_input_tensor=c) adds c back inside the norm program.
"""
import torch
import os
import ttnn

BF16, BFP8 = ttnn.bfloat16, ttnn.bfloat8_b
TILE = ttnn.TILE_LAYOUT
H, D, DM, FF = 20, 64, 1280, 5120          # heads, head dim, d_model, ffn dim
T_SELF, S_ENC, S_PAD = 448, 1500, 1536     # self-attention cache length, encoder frames, padded to a 512 multiple
COORD = ttnn.MeshCoordinate(0, 0)


def osw(t):
    return max(d for d in range(1, 9) if t % d == 0)


class Arena:
    """One lockstep L1 allocation spanning every ring. Rings place their tensors in it as views, so the same
    address range holds different data on different cores (the stock allocator would reserve it on all cores)."""

    def __init__(self, dev, nbytes, x1=9, y1=9, row=2048):
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x1, y1))})
        n = (x1 + 1) * (y1 + 1)
        assert nbytes % row == 0
        # rows of `row` bytes (not one huge row) so that the ordinary sharded<->interleaved programs can move it
        self.mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                     ttnn.ShardSpec(cores, [nbytes // row, row], ttnn.ShardOrientation.ROW_MAJOR))
        self.spec = ttnn.TensorSpec([n * (nbytes // row), row], ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, self.mem)
        self.dev, self.home, self.cores, self.progs = dev, None, cores, {}
        self.images = {}                         # key (e.g. language) -> DRAM copy of the arena
        self.t = ttnn.allocate_tensor_on_device(self.spec, dev)
        self.base, self.size = self.t.buffer_address(), nbytes

    # -- giving the SRAM to somebody else (the encoder) and taking it back -------------------------------------------
    def save(self, key=None):
        """Copy the whole arena to DRAM as image `key` (once per image, after its weights were written)."""
        self.home = self.images[key] = ttnn.sharded_to_interleaved(self.t, ttnn.DRAM_MEMORY_CONFIG)

    def release(self):
        """Free the SRAM for other programs. Views stay valid as descriptions; their contents are lost."""
        if self.t is not None:
            ttnn.deallocate(self.t)
            self.t = None

    def restore(self, key=None, fresh=()):
        """Reload every core's slice from DRAM image `key` (default: the last saved) into the same SRAM addresses
        (one program on all cores). Returns True if `fresh` was written too.
        ARENA_RD=1: our own program (kernels/arena_rd.cpp: both NoCs, the pages straight to their L1 addresses)
        instead of tt-metal's interleaved_to_sharded. fresh: [(DRAM tensor, view inside the arena)] - tensors that
        are rewritten after every restore (the utterance's cross-attention keys / values); the program reads them
        into their views instead of the image's bytes there, and the copies afterwards are not needed."""
        if self.t is not None:
            return False
        img = self.home if key is None else self.images[key]
        if os.environ.get("ARENA_RD", "2") == "0":
            self.t = ttnn.interleaved_to_sharded(img, self.mem)
            assert self.t.buffer_address() == self.base, f"arena moved: {self.t.buffer_address()} != {self.base}"
            return False
        self.t = ttnn.allocate_tensor_on_device(self.spec, self.dev)
        assert self.t.buffer_address() == self.base, f"arena moved: {self.t.buffer_address()} != {self.base}"
        fresh = list(fresh)
        pk = (img.buffer_address(),) + tuple(s.buffer_address() for s, _ in fresh)
        if pk not in self.progs:
            self.progs[pk] = [self._restore_program(img, fresh), None]
        prog, tid = self.progs[pk]
        if tid is not None:                      # (the host's share of a launch: 0.1 ms eager, next to nothing as a trace)
            ttnn.execute_trace(self.dev, tid, cq_id=0, blocking=False)
            return bool(fresh)
        ttnn.generic_op([img, self.t] + [s for s, _ in fresh], prog)
        if os.environ.get("ARENA_TRACE", "1") != "0":
            # once more as a trace of one program (the tensors it names exist, at the addresses they will always have)
            ttnn.synchronize_device(self.dev)
            tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
            ttnn.generic_op([img, self.t] + [s for s, _ in fresh], prog)
            ttnn.end_trace_capture(self.dev, tid, cq_id=0)
            self.progs[pk][1] = tid
        return bool(fresh)

    def _restore_program(self, img, fresh):
        row = img.shape[-1]
        pages = self.size // row
        cl = ttnn.corerange_to_cores(self.cores, None, True)                  # shard i is on core i of this order
        assert self.size % row == 0 and img.shape[0] * row == self.size * len(cl)
        q, sh0, sh0v, rk = (int(os.environ.get(k, d)) for k, d in (("ARENA_Q", "8"), ("ARENA_SH0", "4"), ("ARENA_SH0V", "0"),
                                                                    ("ARENA_ROT", "3")))
        # per core: the views of `fresh` on it as (kind, DRAM address, first tile, tiles, L1 address) and as byte ranges
        views = {}
        tpage = 0
        for i, (src, v) in enumerate(fresh):
            ss = v.memory_config().shard_spec
            vc = ttnn.corerange_to_cores(ss.grid, None, True)
            th, tw = ss.shape[0] // 32, ss.shape[1] // 32
            tp = v.spec.compute_page_size_bytes() if hasattr(v.spec, "compute_page_size_bytes") else 1088
            assert v.dtype == ttnn.bfloat8_b and src.dtype == v.dtype and list(src.shape) == list(v.shape) and tp == 1088
            assert v.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED and v.shape[-1] == ss.shape[1]
            tpage = tp
            off = v.buffer_address() - self.base
            assert 0 <= off and off + th * tw * tp <= self.size
            for j, c in enumerate(vc):                                        # shard j: tile rows j * th .. of the 2-D tensor
                views.setdefault((c.x, c.y), []).append((i % 2, src.buffer_address(), j * th * tw, th * tw, self.base + off, off,
                                                         off + th * tw * tp))
        nv = max((len(v) for v in views.values()), default=0)
        rngs = {}
        for c, vs in views.items():                                           # merged byte ranges -> pages inside them
            assert len(vs) == nv, "every core with views has all of them"
            m = []
            for lo, hi in sorted((v[5], v[6]) for v in vs):
                if m and lo <= m[-1][1]:
                    m[-1][1] = max(m[-1][1], hi)
                else:
                    m.append([lo, hi])
            rngs[c] = [(-(-lo // row), hi // row) for lo, hi in m]
            assert all(b > a for a, b in rngs[c])
        nr = max((len(r) for r in rngs.values()), default=0)
        ct = list(ttnn.TensorAccessorArgs(img).get_compile_time_args())
        for k in range(2):                                                    # (the two layouts of the views' sources)
            ct += list(ttnn.TensorAccessorArgs(fresh[k][0] if fresh else img).get_compile_time_args())
        dm = lambda p: ttnn.DataMovementConfigDescriptor(
            processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[p],
            noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[p], noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
        rt = []
        for i, c in enumerate(cl):
            vs, rs = views.get((c.x, c.y), []), rngs.get((c.x, c.y), [])
            rs = rs + [(pages + 8, pages + 8)] * (nr - len(rs))
            a = [i * pages, pages, self.base, (i * rk) % 8, sh0v if vs else sh0, img.buffer_address()]
            a += [x for r in rs for x in r]
            vs = vs + [(0, img.buffer_address(), 0, 0, self.base, 0, 0)] * (nv - len(vs))
            a += [x for v in vs for x in v[:5]]
            rt.append((c, a))
        kd = [ttnn.KernelDescriptor(
            kernel_source=os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "arena_rd.cpp"),
            core_ranges=self.cores, compile_time_args=ct,
            named_compile_time_args=[("page", row), ("tpage", tpage or 1088), ("q", q), ("who", who), ("nr", nr), ("nv", nv)],
            runtime_args=rt, config=dm(who)) for who in range(2)]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[])


class Ring:
    """A rectangle of cores holding one layer."""

    def __init__(self, dev, gx=10, gy=2, x0=0, y0=0, arena=None):
        self.dev, self.gx, self.gy, self.n = dev, gx, gy, gx * gy
        self.arena, self.cursor = arena, 0
        self.cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x0 + gx - 1, y0 + gy - 1))})
        self.core_list = ttnn.corerange_to_cores(self.cores, None, True)

    def mem(self, layout, shard_hw):
        return ttnn.MemoryConfig(layout, ttnn.BufferType.L1,
                                 ttnn.ShardSpec(self.cores, list(shard_hw), ttnn.ShardOrientation.ROW_MAJOR))

    def ws(self, w, h=32):                       # width-sharded vector / weight, w = columns per core
        return self.mem(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (h, w))

    def hs(self, w, h=32):
        return self.mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (h, w))

    def _put(self, host, shape, dtype, mem):
        """Tensor on this ring: a view placed in the arena when there is one, else an ordinary allocation."""
        if self.arena is None:
            return ttnn.from_torch(host, dtype=dtype, layout=TILE, device=self.dev, memory_config=mem)
        spec = ttnn.TensorSpec(list(shape), dtype, TILE, mem)
        size = spec.compute_consumed_memory_bytes_per_bank(ttnn.get_l1_alignment(self.dev), self.n)
        assert self.cursor + size <= self.arena.size, f"arena full: {self.cursor} + {size} > {self.arena.size}"
        spans = ttnn.PerNodeMeshDeviceMemorySpan({COORD: ttnn.PerNodeDeviceLocalMemorySpan(
            {c: ttnn.NodeLocalSpan(self.arena.base + self.cursor, size) for c in self.core_list})})
        self.cursor += size
        v = ttnn.experimental_create_sram_tensor_view(self.dev, spec, spans)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(host, dtype=dtype, layout=TILE), v)
        return v

    def vec(self, row, dtype=BF16):
        """Width-sharded vector with `row` in tile row 0 (row [m, n]: m rows in the tile rows 0..m-1; same bytes)."""
        m, n = (1, row.numel()) if row.dim() == 1 else row.shape
        x = torch.zeros(1, 1, 32, n)
        x[0, 0, :m] = row
        return self._put(x[:, :, :m, :], (1, 1, m, n), dtype, self.ws(n // self.n))

    def weight(self, wt, dtype=BFP8):
        k, n = wt.shape
        return self._put(wt.reshape(1, 1, k, n).contiguous(), (1, 1, k, n), dtype, self.ws(n // self.n, k))

    def view(self, t, shape, mem, dtype=BF16, tile_offset=0):
        """Another tensor spec over the SRAM bytes of t (optionally starting some bf16 tiles into each shard)."""
        spec = ttnn.TensorSpec(list(shape), dtype, TILE, mem)
        size = spec.compute_consumed_memory_bytes_per_bank(ttnn.get_l1_alignment(self.dev), self.n)
        addr = t.buffer_address() + tile_offset * 2048
        spans = ttnn.PerNodeMeshDeviceMemorySpan({COORD: ttnn.PerNodeDeviceLocalMemorySpan(
            {c: ttnn.NodeLocalSpan(addr, size) for c in self.core_list})})
        return ttnn.experimental_create_sram_tensor_view(self.dev, spec, spans)

    def heads(self, t, tile_offset=0):
        return self.view(t, (1, self.n, 1, D), self.hs(D), tile_offset=tile_offset)

    def gather_cfg(self, k, n, act=None):
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(self.gx, self.gy), in0_block_w=k // self.n // 32,
            out_subblock_h=1, out_subblock_w=osw(n // self.n // 32), per_core_M=1, per_core_N=n // self.n // 32,
            fuse_batch=True, fused_activation=act, mcast_in0=False, gather_in0=True)


def fold_layer(sd, i, c_in):
    """Host-side algebra for decoder layer i. Returns matrices in x @ W form, biases, and the constants c."""
    p = f"model.decoder.layers.{i}."
    g = lambda k: sd[p + k].float()
    out = {}
    # self attention: [q_h | k_h | v_h] per head, layer norm folded in
    g1, b1 = g("self_attn_layer_norm.weight"), g("self_attn_layer_norm.bias")
    wq, wk, wv = g("self_attn.q_proj.weight").T, g("self_attn.k_proj.weight").T, g("self_attn.v_proj.weight").T
    bq = b1 @ wq + g("self_attn.q_proj.bias")
    bk = b1 @ wk
    bv = b1 @ wv + g("self_attn.v_proj.bias")
    cat = lambda q, k, v: torch.stack([q.reshape(-1, H, D), k.reshape(-1, H, D), v.reshape(-1, H, D)], 2).reshape(-1, 3 * DM)
    out["w_qkv"] = cat(g1[:, None] * wq, g1[:, None] * wk, g1[:, None] * wv)
    out["b_qkv"] = cat(bq[None], bk[None], bv[None])[0]
    out["w_o"] = g("self_attn.out_proj.weight").T
    c1 = c_in + g("self_attn.out_proj.bias")
    # cross attention
    g2, b2 = g("encoder_attn_layer_norm.weight"), g("encoder_attn_layer_norm.bias")
    wcq = g("encoder_attn.q_proj.weight").T
    out["w_cq"] = g2[:, None] * wcq
    out["b_cq"] = b2 @ wcq + g("encoder_attn.q_proj.bias")
    out["w_co"] = g("encoder_attn.out_proj.weight").T
    c2 = c1 + g("encoder_attn.out_proj.bias")
    out["w_ck"] = g("encoder_attn.k_proj.weight").T
    out["w_cv"], out["b_cv"] = g("encoder_attn.v_proj.weight").T, g("encoder_attn.v_proj.bias")
    # feed forward
    g3, b3 = g("final_layer_norm.weight"), g("final_layer_norm.bias")
    w1 = g("fc1.weight").T
    out["w_fc1"] = g3[:, None] * w1
    out["b_fc1"] = b3 @ w1 + g("fc1.bias")
    out["w_fc2"] = g("fc2.weight").T
    c3 = c2 + g("fc2.bias")
    out["c"] = [c_in, c1, c2, c3]
    return out


# DL_MM_LOFI: weight matmuls of the merged layer program with ONE multiplier pass (kernels/dl_compute.cpp). The pass
# reads 5 significant bits of the weights, so those matrices are rounded to 5 bits here, and the biases that go through
# their MOP are stored as two terms of at most 5 bits (rows 0 and 1) whose sum is the bfloat16 bias stored otherwise.
#   1: q/k/v and fc1 (the stages that get faster);  2: all six matrices.
#   r1 / r2: only the rounding of those matrices, two passes as before (to check that one pass loses nothing).
MM_LOFI = os.environ.get("DL_MM_LOFI", "0")
assert MM_LOFI in ("0", "1", "2", "r1", "r2"), MM_LOFI
LOFI_W = {"0": (), "1": ("w_qkv", "w_fc1"), "2": ("w_qkv", "w_o", "w_cq", "w_co", "w_fc1", "w_fc2")}[MM_LOFI[-1]]
LOFI_B = {"0": (), "1": ("b_qkv", "b_fc1"), "2": ("b_qkv", "b_cq", "b_fc1")}[MM_LOFI if MM_LOFI in ("1", "2") else "0"]


def round_bits(v, n=5):
    """v rounded to n significant bits (to nearest)"""
    m, e = torch.frexp(v.double())
    return torch.ldexp(torch.round(m * 2 ** n) / 2 ** n, e).to(v.dtype)


def bias_terms(row):
    """[2, n]: the bfloat16 value of every element as its upper 5 significant bits + the rest (3 bits)"""
    n = row.numel()
    b16 = ttnn.to_torch(ttnn.from_torch(row.reshape(1, 1, 1, n).float(), dtype=BF16, layout=TILE)).float().reshape(-1).double()
    m, e = torch.frexp(b16)
    hi = torch.ldexp(torch.trunc(m * 32) / 32, e)
    out = torch.stack([hi, b16 - hi]).float()
    assert torch.equal(out.double().sum(0), b16)
    return out


class SramLayer:
    def __init__(self, dev, ring, f, opts=None):
        o = dict(mm_fidelity=ttnn.MathFidelity.HiFi2, h_dtype=BF16, self_chunk=0, cross_chunk=512,
                 split_fc2=False, kv_dtype=BFP8, mm_fp32=0, mm_l1acc=1, at_fp32=0, ln_fp32=0, at_fidelity=ttnn.MathFidelity.HiFi2)
        o.update(opts or {})
        if LOFI_W:
            f = dict(f, **{k: round_bits(f[k]) for k in LOFI_W})
        self.dev, self.r, self.o, self.f = dev, ring, o, f
        r = ring
        self.w = {k: r.weight(f[k]) for k in ("w_qkv", "w_o", "w_cq", "w_co", "w_fc1")}
        if o["split_fc2"]:
            # h is two half-width vectors (first/last 4 tiles of each core's shard); rows of fc2 follow that order
            idx = torch.arange(FF).reshape(H, 2, FF // H // 2)
            self.fc2_rows = [idx[:, j].reshape(-1) for j in range(2)]
            self.w["w_fc2a"], self.w["w_fc2b"] = (r.weight(f["w_fc2"][rows]) for rows in self.fc2_rows)
        else:
            self.w["w_fc2"] = r.weight(f["w_fc2"])
        if o.get("bias5"):
            # DL_BIAS5 (fused.py): the biases are packed into one strip per core later (sram_fused.pack_bias); nothing
            # reads these tensors then (the per-op path asserts on paired layers)
            self.b_qkv = self.b_cq = self.b_fc1 = None
            self.c = [None] * 3
        else:
            vb = lambda k: r.vec(bias_terms(f[k]) if k in LOFI_B else f[k])
            self.b_qkv, self.b_cq, self.b_fc1 = vb("b_qkv"), vb("b_cq"), vb("b_fc1")
            self.c = [r.vec(c) if float(c.abs().max()) > 0 else None for c in f["c"][:3]]
        zeros = lambda n: ttnn.from_torch(torch.zeros(H, 1, n, D), dtype=o["kv_dtype"], layout=TILE, device=dev,
                                          memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.kc, self.vc = zeros(T_SELF), zeros(T_SELF)
        self.kx, self.vx = zeros(S_PAD), zeros(S_PAD)
        self.pos_x = ttnn.from_torch(torch.full((H,), S_ENC - 1, dtype=torch.int32), dtype=ttnn.int32, device=dev)
        arch = dev.arch()
        self.mm_k = ttnn.init_device_compute_kernel_config(arch, math_fidelity=o["mm_fidelity"], math_approx_mode=False,
                                                           fp32_dest_acc_en=bool(o["mm_fp32"]), packer_l1_acc=bool(o["mm_l1acc"]),
                                                           dst_full_sync_en=True)
        self.ln_k = ttnn.init_device_compute_kernel_config(arch, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                           fp32_dest_acc_en=bool(o["ln_fp32"]), packer_l1_acc=False)
        self.at_k = ttnn.init_device_compute_kernel_config(arch, math_fidelity=o["at_fidelity"], math_approx_mode=False,
                                                           fp32_dest_acc_en=bool(o["at_fp32"]), packer_l1_acc=False)
        self.ln_pc = ttnn.LayerNormShardedMultiCoreProgramConfig(compute_with_storage_grid_size=[r.gx, r.gy], subblock_w=2,
                                                                 block_h=1, block_w=2, inplace=False)
        sd = lambda ch: ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(r.gx, r.gy), sub_core_grids=r.cores,
                                               exp_approx_mode=False, q_chunk_size=0, k_chunk_size=ch)
        self.self_pc, self.cross_pc = sd(o["self_chunk"]), sd(o["cross_chunk"])
        self.gelu = [ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 0.0)]
        self.ops = 0
        self.dbg = None

    # -- per utterance ---------------------------------------------------------------------------------------------
    def set_encoder(self, enc):
        """Cross-attention keys/values for this utterance (host algebra here; a per-utterance cost, not per token)."""
        f = self.f
        k = (enc @ f["w_ck"]).reshape(S_ENC, H, D).permute(1, 0, 2)
        v = (enc @ f["w_cv"] + f["b_cv"]).reshape(S_ENC, H, D).permute(1, 0, 2)
        for src, dst in ((k, self.kx), (v, self.vx)):
            pad = torch.zeros(H, 1, S_PAD, D)
            pad[:, 0, :S_ENC] = src
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(pad, dtype=self.o["kv_dtype"], layout=TILE), dst)

    def new_stream(self, x):
        """Host vector -> stream tensor on this ring (s = x - c)."""
        t = torch.zeros(1, 1, 32, DM)
        t[0, 0, 0] = x - self.f["c"][0]
        return ttnn.from_torch(t[:, :, :1, :], dtype=BF16, layout=TILE, device=self.dev, memory_config=self.r.ws(D))

    def read_stream(self, s):
        return ttnn.to_torch(s).float().reshape(-1, DM)[0] + self.f["c"][3]

    # -- per token -------------------------------------------------------------------------------------------------
    def _mm(self, x, w, k, n, out=None, dtype=BF16):
        self.ops += 1
        r = self.r
        return ttnn.matmul(x, self.w[w], program_config=r.gather_cfg(k, n), memory_config=r.ws(n // r.n),
                           compute_kernel_config=self.mm_k, dtype=dtype, optional_output_tensor=out)

    def _ln(self, c):
        self.ops += 1
        return ttnn.layer_norm(self.s, residual_input_tensor=c, weight=None, bias=None, epsilon=1e-5, program_config=self.ln_pc,
                               memory_config=self.r.ws(D), compute_kernel_config=self.ln_k)

    def _attn(self, q, k, v, pos, pc):
        self.ops += 1
        return ttnn.transformer.scaled_dot_product_attention_decode(
            q, k, v, cur_pos_tensor=pos, scale=D ** -0.5, program_config=pc, compute_kernel_config=self.at_k,
            memory_config=self.r.hs(D))

    def _acc(self, o):
        self.ops += 1
        ttnn.add(self.s, o, output_tensor=self.s)
        ttnn.deallocate(o)

    def tap(self, name, t, n):
        """Debug: copy row 0 of a ring vector to the host (only when self.dbg is a dict)."""
        if self.dbg is not None:
            self.dbg[name] = ttnn.to_torch(t).float().reshape(-1, n)[0].clone()

    def step(self, s, pos):
        """One token through this layer; s is the stream tensor on this ring, updated in place."""
        assert getattr(self, "partner", None) is None, \
            "DL_W40: the weights are rewritten for the merged layer programs; the per-op path would compute wrong values"
        r = self.r
        self.s = s
        # self attention (qkv / q2 live only while attention runs: no room to keep them next to the weights)
        y = self._ln(self.c[0])
        self.tap("z1", y, DM)
        qkv = self._mm(y, "w_qkv", DM, 3 * DM)
        ttnn.deallocate(y)
        ttnn.add(qkv, self.b_qkv, output_tensor=qkv)
        self.tap("qkv", qkv, 3 * DM)
        q, k, v = (r.heads(qkv, tile_offset=2 * j) for j in range(3))
        ttnn.experimental.paged_update_cache(self.kc, k, update_idxs_tensor=pos, page_table=None)
        ttnn.experimental.paged_update_cache(self.vc, v, update_idxs_tensor=pos, page_table=None)
        self.ops += 3
        a = self._attn(q, self.kc, self.vc, pos, self.self_pc)
        ttnn.deallocate(qkv)
        self.tap("a1", r.view(a, (1, 1, 1, DM), r.ws(D)), DM)
        o = self._mm(r.view(a, (1, 1, 1, DM), r.ws(D)), "w_o", DM, DM)
        ttnn.deallocate(a)
        self.tap("o1", o, DM)
        self._acc(o)
        # cross attention
        y = self._ln(self.c[1])
        self.tap("z2", y, DM)
        q2 = self._mm(y, "w_cq", DM, DM)
        ttnn.deallocate(y)
        ttnn.add(q2, self.b_cq, output_tensor=q2)
        self.tap("q2", q2, DM)
        self.ops += 1
        a = self._attn(r.heads(q2), self.kx, self.vx, self.pos_x, self.cross_pc)
        ttnn.deallocate(q2)
        self.tap("a2", r.view(a, (1, 1, 1, DM), r.ws(D)), DM)
        o = self._mm(r.view(a, (1, 1, 1, DM), r.ws(D)), "w_co", DM, DM)
        ttnn.deallocate(a)
        self.tap("o2", o, DM)
        self._acc(o)
        # feed forward
        y = self._ln(self.c[2])
        self.tap("z3", y, DM)
        h = self._mm(y, "w_fc1", DM, FF, dtype=self.o["h_dtype"])
        ttnn.deallocate(y)
        self.tap("h_pre", h, FF)
        ttnn.add(h, self.b_fc1, output_tensor=h, activations=self.gelu)
        self.tap("h", h, FF)
        self.ops += 1
        if self.o["split_fc2"]:
            half = FF // 2
            for j, w in enumerate(("w_fc2a", "w_fc2b")):
                hv = r.view(h, (1, 1, 1, half), r.ws(half // r.n), tile_offset=4 * j)
                self._acc(self._mm(hv, w, half, DM))
        else:
            self._acc(self._mm(h, "w_fc2", FF, DM))
        ttnn.deallocate(h)


class SramDecoder:
    """4 layers on 4 rings (rows 0-7), final layer norm, vocabulary table on a 5th ring (rows 8-9).
    A table too big for the 5th ring's share of the arena is split: "hot" columns in SRAM, the rest ("cold") in DRAM
    multiplied by a stock matmul every token (see add_table).
    Option vocab=dram: no vocabulary column in SRAM; the whole table is one 8-bit DRAM table multiplied every token by
    the stock 1D multicast matmul (grid / per_core_N / in0_block_w / subblock: options vgrid=11x10, vpcn, vbw, vsb);
    the final norm's output goes from the last layer ring straight to the matmul, the vocabulary ring's share of the
    arena (rows 8-9) is left unused.
    Option vp=1 (needs merged=1): the vocabulary step is our own program (vocab_prog.py) - table columns resident on
    the spare core column and in vp_tail (default 2) x 43,520 B more arena on every other core, the rest streamed from
    DRAM; argmax, token and position feedback inside the program. Options vp_fid (hifi2|hifi3|hifi4), vp_a, vp_rd.
    Option lnp (with merged=1; fused.layer_program): the layer norms' sum(x) and sum(x^2) are added up from partial
    sums that every core computes over its own 64 values and sends with the stream, instead of two 40-step products
    over the gathered stream on every core. lnp=hifi2: the partial products at the fidelity of the previous
    statistics (the recommended setting, sram_whisper.DEC_DEFAULTS); lnp=1: at HiFi4; unset / 0: off."""

    HOT_TILES = 15                               # tile columns per core in one vocabulary gather matmul (fits)

    def __init__(self, dev, sd, keep, opts=None, n_layers=4, hot_score=None):
        self.dev = dev
        self.opts = dict(cross_chunk=256, split_fc2=True)
        self.opts.update(opts or {})
        self.vdram = self.opts.get("vocab") == "dram"
        assert self.opts.get("vocab", "sram") in ("sram", "dram"), self.opts["vocab"]
        # fused: + the 1.0 tile; lnf: + a tile of ones and the separate output biases; merged: + the scratch area the
        # dense vectors travel through (18432), an identity tile (1088) and the final norm's gamma/beta (8192)
        self.merged = bool(self.opts.get("merged"))
        self.vp = None
        # DL_BIAS5 (fused.py, sram_fused.pack_bias): the biases of paired layers (DL_W40=1: layers 0-1, 2-3 share fc1 and
        # q/k/v, which needs an even layer count and lnp) packed into a 5-tile strip per core; other settings keep the
        # old layout (DL_W40=0 / fc1: other widths; DL_MM_LOFI: two rows per bias)
        self.bias5 = False
        if self.merged:
            import fused as FU
            self.bias5 = FU.BIAS5 and FU.W40_QKV and n_layers % 2 == 0 and bool(self.opts.get("lnp")) and not LOFI_B
        size = 1_267_712 + (2048 if self.opts.get("fused") else 0) + (2048 if self.opts.get("lnf") else 0) \
            + (28_672 if self.merged else 0)
        if self.merged:
            import fused as FU
            size += (4096 if FU.TAGW else 0) + (4096 if FU.S192 else 0)     # (DL_S192: measurement only; 3840 B used, the arena grows in 2048-B rows)      # DA_TAGW: the slot area gat of the scratch area (3200 B; DA_TAGW=2 / 3: 3840 B; fused.py)
        if int(self.opts.get("vp", 0)):
            # the vocabulary program: the arena also spans the spare column (x = 10) and gets a tail for table columns
            import vocab_prog
            assert self.merged and self.vdram, "vp=1 needs merged=1 vocab=dram"
            tail = int(self.opts.get("vp_tail", 2))
            self.arena = Arena(dev, size + vocab_prog.tail_bytes(tail), x1=10)
            fid = dict(hifi2=ttnn.MathFidelity.HiFi2, hifi3=ttnn.MathFidelity.HiFi3, hifi4=ttnn.MathFidelity.HiFi4)
            self.vp = vocab_prog.VocabProg(dev, self.arena, tail=tail, fidelity=fid[str(self.opts.get("vp_fid", "hifi3"))],
                                           rd_noc=str(self.opts.get("vp_rd", "rows6")), debug=bool(self.opts.get("vp_debug")))
        else:
            self.arena = Arena(dev, size)
        self.rings = [Ring(dev, 10, 2, 0, 2 * i, self.arena) for i in range(n_layers + 1)]
        c = torch.zeros(DM)
        self.layers = []
        for i in range(n_layers):
            f = fold_layer(sd, i, c)
            # lnf (layer norms fused into the matmuls): the stream holds the true hidden state, no constant kept aside
            c = torch.zeros(DM) if self.opts.get("lnf") else f["c"][3]
            if self.opts.get("fused"):          # our gather-matmul program with the additions folded in
                from sram_fused import FusedLayer as layer_cls
            else:
                layer_cls = SramLayer
            self.layers.append(layer_cls(dev, self.rings[i], f, dict(self.opts, bias5=self.bias5)))
        last, voc = self.rings[n_layers - 1], self.rings[n_layers]
        # (read only by the per-op path's final norm, which a paired decoder cannot run: not kept with DL_BIAS5)
        self.c_final = None if self.bias5 else last.vec(c)
        if self.opts.get("xattn"):
            # cross attention computed on rows 8-9 with every layer's keys/values resident there (our own program);
            # that SRAM is free only when the vocabulary table is in DRAM
            assert self.vdram and self.opts.get("fused"), "xattn=1 needs vocab=dram and fused=1"
            assert not self.opts.get("lnf") or self.opts.get("fused")
            from sram_fused import xattn_consts
            consts = xattn_consts(voc)
            for l in self.layers:
                l.enable_xattn(voc, consts)
        g, b = sd["model.decoder.layer_norm.weight"].float(), sd["model.decoder.layer_norm.bias"].float()
        rm = lambda v: ttnn.from_torch(v.reshape(1, 1, DM // 32, 32), dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        self.gamma, self.beta = rm(g), rm(b)
        if self.merged:
            # one program per layer (fused.layer_program); the last one also applies the final norm and leaves its
            # output in DRAM for the vocabulary matmul
            assert self.vdram and self.opts.get("xattn"), "merged=1 needs vocab=dram xattn=1"
            for l in self.layers:
                l.enable_merged()
            import fused as FU
            if FU.W40 and (n_layers % 2 or not self.opts.get("lnp")):
                # the default DL_W40=1 simply does not apply to such a decoder; asking for it explicitly is an error
                assert "DL_W40" not in os.environ, "DL_W40 needs an even layer count and lnp"
                # ... but DA_M1 (the split form of message 1, default with DL_W40) must then be off as well: the layer
                # programs send [q | k | v] contiguously while da_io.cpp would copy K's second half and V 64 B off,
                # silently
                assert not FU.M1, ("a decoder without W40 pairs (odd layer count or no lnp) needs DA_M1=0 in the environment: "
                                   "with DA_M1=1 the attention cores read K and V from the wrong offsets")
            elif FU.W40:                         # DL_W40: layers 0-1 and 2-3 share their fc1 and q/k/v (fused.py)
                for a in range(0, n_layers, 2):
                    A, B = self.layers[a], self.layers[a + 1]
                    A.enable_w40(B)
                    B.enable_w40(A)
                if self.bias5:                   # DL_BIAS5: the strips (the last one with the final norm's gamma, beta)
                    for a, l in enumerate(self.layers):
                        l.pack_bias((g, b) if a == n_layers - 1 else None)
                if FU.LNS_K and n_layers % 4 == 0:   # DL_LNS (fused.py): layer L's stats cores are on ring n - 1 - L
                    for a, l in enumerate(self.layers):
                        l.stats, l.lidx = self.layers[n_layers - 1 - a], a
            gb = (None, None) if self.bias5 else (last.vec(g), last.vec(b))     # (DL_BIAS5: in the last layer's strip)
            if self.vp is not None:              # dense, vp.y_rep copies (read by every core of the vocabulary program)
                self.fin = dict(gamma=gb[0], beta=gb[1], y=self.vp.yd, rep=self.vp.y_rep)
            else:
                self.fin = dict(gamma=gb[0], beta=gb[1],
                                y=ttnn.allocate_tensor_on_device(ttnn.TensorSpec([1, 1, 1, DM], BF16, TILE, ttnn.DRAM_MEMORY_CONFIG), dev))
        self.voc, self.proj = voc, sd["proj_out.weight"]
        self.ln_k = self.layers[0].ln_k
        self.mm_k = self.layers[0].mm_k
        self.ln_pc = self.layers[0].ln_pc
        self.ops = 0
        self.use(self.add_table(keep, hot_score))
        if self.vp is not None:
            # the vocabulary program's resident tail (vp.grid: every core of rows 0-9, x 0-9) takes the last
            # tail * 43,520 B of the arena from vp.tail0 on; Ring._put only checks the arena size, so the rings that
            # share those cores (layers, final norm, attention ring) must end below it. ARENA_FREE=1 prints the margins.
            free = [self.vp.tail0 - r.cursor for r in self.rings]
            assert min(free) >= 0, f"ring allocations run into the vocabulary tail at {self.vp.tail0}: free {free}"
            assert all(r.cursor <= lo for lo, r in zip(self.vp_lo, self.rings)), (self.vp_lo, [r.cursor for r in self.rings])
            if os.environ.get("ARENA_FREE") == "1":
                print(f"INFO arena {self.arena.size} B, vocabulary tail from {self.vp.tail0}: free below it per ring "
                      f"(layers 0..{n_layers - 1}, attention ring) {free}; spare column cursor {self.vp.col.cursor}; "
                      f"ring cursors {[r.cursor for r in self.rings]}; this table's first resident column per ring "
                      f"{self.vp_lo}, free below it {[lo - r.cursor for lo, r in zip(self.vp_lo, self.rings)]}; "
                      f"DL_BIAS5 {self.bias5}", flush=True)
        if os.environ.get("ADDR_INFO") == "1" and self.merged:    # (NoC ordering audit: base addresses modulo 64)
            print(f"INFO addresses mod 64: layer scratch {[l.sc.buffer_address() % 64 for l in self.layers]}, attention "
                  f"scratch {self.layers[0].xc['asc'].buffer_address() % 64}, collector state "
                  f"{self.vp.st.buffer_address() % 64 if self.vp is not None else None}, arena base {self.arena.base % 64}",
                  flush=True)

    def add_table(self, keep, hot_score=None):
        """Vocabulary table over the kept tokens, written into the vocabulary ring's share of the arena (the same bytes
        for every table: the caller saves one arena image per table). Padded to a multiple of 20 tiles with copies of
        its column 0. If the tokens do not fit there, the highest-`hot_score` ones fill the share ("hot") and the rest
        ("cold", padded to a tile with copies of its column 0) go to an 8-bit table in DRAM; logits = [hot | cold].
        The SRAM part is stored as one or more tables of at most HOT_TILES tile columns per core, one gather matmul
        each (a 29-tile output does not fit next to the arena: its buffers clash with L1 buffers).
        Returns a dict: cols = token id of every logits column, pad = padded-copy columns, tensors."""
        voc, keep = self.voc, list(keep)
        if self.vdram:
            return self._dram_table(keep)
        col_bytes = ttnn.TensorSpec([1, 1, DM, 32 * voc.n], BFP8, TILE, voc.ws(32, DM)).compute_consumed_memory_bytes_per_bank(
            ttnn.get_l1_alignment(self.dev), voc.n)
        cap = self.arena.size // col_bytes * 32 * voc.n                     # columns the ring's share can hold
        hot, cold = keep, []
        if len(keep) > cap:
            sc = [float(hot_score[t]) if hot_score is not None else 0.0 for t in keep]
            top = set(sorted(range(len(keep)), key=lambda i: -sc[i])[:cap])     # stable: ties in keep order
            hot = [t for i, t in enumerate(keep) if i in top]
            cold = [t for i, t in enumerate(keep) if i not in top]
        e = self.proj.float()[hot].T                                        # 1280 x n_hot
        n = -(-e.shape[1] // (voc.n * 32)) * voc.n * 32
        voc.cursor = 0
        e = torch.cat([e, e[:, :1].expand(-1, n - e.shape[1])], 1)
        parts, j, per = [], 0, n // (voc.n * 32)
        while j < per:
            t = min(self.HOT_TILES, per - j)
            parts.append((voc.weight(e[:, j * voc.n * 32:(j + t) * voc.n * 32].contiguous()), t * voc.n * 32))
            j += t
        tab = dict(keep=hot + cold, n_hot=n, n_table=n, cold=None, cold_pc=None, parts=parts, table=parts[0][0])
        cols, pad = hot + [hot[0]] * (n - len(hot)), [False] * len(hot) + [True] * (n - len(hot))
        if cold:
            nc = -(-len(cold) // 32) * 32
            ec = self.proj.float()[cold].T
            w = torch.cat([ec, ec[:, :1].expand(-1, nc - len(cold))], 1)
            tab["cold"] = ttnn.from_torch(w.reshape(1, 1, DM, nc), dtype=BFP8, layout=TILE, device=self.dev,
                                          memory_config=ttnn.DRAM_MEMORY_CONFIG)
            # 1D matmul, vector multicast over the whole grid, each core streams its columns from DRAM (cold_probe.py)
            g = self.dev.compute_with_storage_grid_size()
            pcn = -(-nc // 32 // (g.x * g.y))
            tab["cold_pc"] = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=g, in0_block_w=2, out_subblock_h=1, out_subblock_w=max(d for d in (1, 2, 4) if pcn % d == 0),
                per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)
            tab["n_table"] = n + nc
            cols += cold + [cold[0]] * (nc - len(cold))
            pad += [False] * len(cold) + [True] * (nc - len(cold))
        tab["cols"], tab["pad"] = cols, torch.tensor(pad)
        return tab

    def dram_pc(self, nc):
        """1D multicast program config for an nc-column DRAM table (vector multicast, each core streams its columns).
        Defaults: whole compute grid, per_core_N = columns / cores rounded up, in0_block_w 2, largest subblock <= 4."""
        o = self.opts
        g = self.dev.compute_with_storage_grid_size()
        gx, gy = (int(v) for v in str(o["vgrid"]).split("x")) if "vgrid" in o else (g.x, g.y)
        nt = nc // 32
        pcn = int(o.get("vpcn") or -(-nt // (gx * gy)))
        assert pcn * gx * gy >= nt, f"per_core_N {pcn} x {gx}x{gy} cores < {nt} tiles"
        sb = int(o.get("vsb") or max(d for d in (1, 2, 4) if pcn % d == 0))
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=int(o.get("vbw", 2)), out_subblock_h=1,
            out_subblock_w=sb, per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)

    def _dram_table(self, keep):
        """vocab=dram: every kept token in one 8-bit DRAM table (keep order), padded to a tile with copies of column 0."""
        nc = -(-len(keep) // 32) * 32
        e = self.proj.float()[keep].T
        if self.vp is not None:
            # our vocabulary program: resident columns in the arena (the same bytes for every table: one arena image
            # per table), the rest in DRAM pages. Columns len(keep).. are padding that never wins.
            a = self.opts.get("vp_a")
            from vocab_prog import ATT_Y0
            # VP_ROLE: more resident columns on the attention cores (rows 8-9) and (VP_ROLE=2, when the layer rings
            # leave room: DL_BIAS5) on the layer rings' cores
            ring_end = max(r.cursor for r in self.rings if r.core_list[0].y < ATT_Y0)
            ta, sa, tr = self.vp.role(len(keep), ring_end)
            # no arena allocation of a ring may reach into a resident vocabulary column of its cores (per core role:
            # rows 0-7 hold tr (default `vp_tail`) columns from ring_first(tr), the attention cores ta from att_first(ta))
            self.vp_lo = []
            for r in self.rings:
                lo = self.vp.att_first(ta) if ta is not None and r.core_list[0].y >= ATT_Y0 else \
                    self.vp.ring_first(tr) if tr is not None else self.vp.tail0
                assert r.cursor <= lo, f"ring at y {r.core_list[0].y}: allocations end at {r.cursor} > first vocabulary column {lo}"
                self.vp_lo.append(lo)
            vt = self.vp.table(e.contiguous(), int(a) if a else None, ta=ta, sa=sa, tr=tr)
            return dict(keep=keep, n_hot=0, n_table=nc, cold=None, cold_pc=None, parts=[], table=None,
                        vp=vt,
                        cols=keep + [keep[0]] * (nc - len(keep)), pad=torch.tensor([False] * len(keep) + [True] * (nc - len(keep))))
        w = torch.cat([e, e[:, :1].expand(-1, nc - len(keep))], 1)
        cold = ttnn.from_torch(w.reshape(1, 1, DM, nc).contiguous(), dtype=BFP8, layout=TILE, device=self.dev,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return dict(keep=keep, n_hot=0, n_table=nc, cold=cold, cold_pc=self.dram_pc(nc), parts=[], table=None,
                    cols=keep + [keep[0]] * (nc - len(keep)), pad=torch.tensor([False] * len(keep) + [True] * (nc - len(keep))))

    def use(self, tab):
        """Table for the next steps (its SRAM part must be what the arena holds: restore its image)."""
        self.tab, self.keep, self.table, self.cold = tab, tab["keep"], tab["table"], tab["cold"]
        self.n_hot, self.n_table, self.parts = tab["n_hot"], tab["n_table"], tab["parts"]

    def set_encoder(self, enc):
        for l in self.layers:
            l.set_encoder(enc)

    def step(self, s, pos):
        """s: stream on ring 0. Returns (stream on the last ring, logits over the table on the vocabulary ring;
        with a split table: [hot | cold] logits interleaved in L1)."""
        for l in self.layers:
            l.ops = 0
        for i, l in enumerate(self.layers):
            if i:
                t = ttnn.reshard(s, l.r.ws(D))
                ttnn.deallocate(s)
                s = t
            l.step(s, pos)
        last = self.layers[-1].r
        y = ttnn.layer_norm(s, residual_input_tensor=self.c_final, weight=self.gamma, bias=self.beta, epsilon=1e-5,
                            program_config=self.ln_pc, memory_config=last.ws(D), compute_kernel_config=self.ln_k)
        if self.vdram:                           # straight from the last layer ring to the DRAM-table matmul
            logits = self.vocab(y)
            ttnn.deallocate(y)
            self.ops = sum(l.ops for l in self.layers) + len(self.layers) - 1 + 3      # norm, to interleaved, matmul
            return s, logits
        yv = ttnn.reshard(y, self.voc.ws(D))
        ttnn.deallocate(y)
        logits = self.vocab(yv)
        ttnn.deallocate(yv)
        self.ops = sum(l.ops for l in self.layers) + len(self.layers) - 1 + 3 + (2 * len(self.parts) + (2 if self.cold is not None else 0) if len(self.parts) > 1 or self.cold is not None else 0)
        return s, logits

    def step_merged(self, pos, first, upto=None, logits=True, kv_last=False):
        """One token with one launch per layer. first: dict(tok=, embed=, pembed=) - uint32 token index in DRAM and the
        row-major bfloat16 token / position tables in DRAM; pos: int32 position (element 0) in DRAM.
        Returns the logits over the table (interleaved in L1). upto=k (debug): only the first k layers, no logits.
        logits=False: all layers (caches updated, final vector written) without the vocabulary matmul.
        kv_last=True (with logits=False): the last layer only up to its self-attention key/value cache rows (no final
        vector; FusedLayer.merged kv_only) - for steps whose output nothing reads but whose cache rows later steps need.
        vp=1: the vocabulary program also writes the argmax into first["tok"] and increments pos; logits="dump": it
        leaves the float32 logits in DRAM (row major, returned), logits=True: it does not (returns None).
        first["ts"] (vp=1, timestamp mode, sram_whisper.py TS_RULES): the timestamp rules' state tensor - the program
        variant that applies Whisper's timestamp rules (vocab_prog.py run(ts=)) chooses the token."""
        n = len(self.layers)
        assert not kv_last or (not logits and upto is None and n > 1)
        for i, l in enumerate(self.layers[:upto]):
            l.ops = 0
            if kv_last and i == n - 1:
                l.merged(pos, kv_only=True)
                continue
            l.merged(pos, nxt=self.layers[i + 1] if i + 1 < n else None, first=first if i == 0 else None,
                     last=self.fin if i == n - 1 else None)
        if (upto is not None and upto < n) or not logits:
            return None
        self.ops = n + 1
        if self.vp is not None:
            self.vp.run(self.tab["vp"], first["tok"], pos, logits=logits == "dump", hist=first.get("hist"), ts=first.get("ts"))
            return self.tab["vp"]["lg"] if logits == "dump" else None
        return ttnn.matmul(self.fin["y"], self.cold, program_config=self.tab["cold_pc"], memory_config=ttnn.L1_MEMORY_CONFIG,
                           compute_kernel_config=self.mm_k, dtype=BF16)

    def vocab(self, yv):
        """Logits of the final vector yv (width-sharded on the vocabulary ring): sharded on that ring for a one-part
        table, else [hot parts | cold] interleaved in L1."""
        out = []
        for w, nw in self.parts:
            logits = ttnn.matmul(yv, w, program_config=self.voc.gather_cfg(DM, nw),
                                 memory_config=self.voc.ws(nw // self.voc.n), compute_kernel_config=self.mm_k, dtype=BF16)
            if len(self.parts) > 1 or self.cold is not None:
                out.append(ttnn.sharded_to_interleaved(logits, ttnn.L1_MEMORY_CONFIG))
                ttnn.deallocate(logits)
        if self.cold is not None:
            x = ttnn.sharded_to_interleaved(yv, ttnn.L1_MEMORY_CONFIG)
            out.append(ttnn.matmul(x, self.cold, program_config=self.tab["cold_pc"], memory_config=ttnn.L1_MEMORY_CONFIG,
                                   compute_kernel_config=self.mm_k, dtype=BF16))
            ttnn.deallocate(x)
        if len(out) == 1:                        # vocab=dram: the DRAM-table matmul's output is the whole logits
            return out[0]
        if out:
            logits = ttnn.concat(out, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
            for t in out:
                ttnn.deallocate(t)
        return logits
