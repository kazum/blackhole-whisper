"""Decoder layer of sram_decoder.py with our own gather-matmul program (fused.py) in place of "matmul, then add".

Per layer: the 7 additions (2 biases, bias + GELU, 4 accumulations into the residual stream) move into the matmul
launches before them: 21 device ops per layer become 14. Layer norms, cache updates and attention stay tt-metal's.
Selected with the decoder option fused=1.
"""
import os
import torch
import ttnn
import sram_decoder as S
import fused as FU

DM, FF, D, H = S.DM, S.FF, S.D, S.H


def xattn_consts(aring):
    """Constant tiles of the cross-attention program on the attention ring (shared by all layers)."""
    n = FU.XA_CHUNK * 32
    kb = torch.zeros(1, H, 32, n)
    kb[0, :, 0, S.S_ENC - (FU.XA_KEYS - n):] = -1.0e4          # padding keys of the last chunk get no weight
    one = torch.zeros(1, H, 32, 32)
    one[:, :, 0, 0] = 1.0
    o2 = torch.zeros(1, H, 32, 64)
    o2[:, :, :, :32] = 1.0                                       # first tile all ones (see fused.xattn)
    return dict(kbias=aring._put(kb[:, :, :1], (1, H, 1, n), S.BF16, aring.hs(n)),
                one=aring._put(one, (1, H, 32, 32), S.BF16, aring.hs(32)),
                ones2=aring._put(o2, (1, H, 32, 64), S.BFP8, aring.hs(64)))


def raw_area(ring, nbytes, init=None):
    """Scratch area of nbytes per core in the ring's share of the arena, as an int32 row-major tensor: zeros, or
    on every core the int32 words of `init`."""
    w = nbytes // 4
    RM = ttnn.ROW_MAJOR_LAYOUT
    z = torch.zeros(1, ring.n, 1, w, dtype=torch.int32)
    if init is not None:
        z[:] = init.reshape(1, 1, 1, w)
    host = ttnn.from_torch(z, dtype=ttnn.int32, layout=RM)
    if ring.arena is None:
        return host.to(ring.dev, ring.hs(w, 1))
    spec = ttnn.TensorSpec([1, ring.n, 1, w], ttnn.int32, RM, ring.hs(w, 1))
    size = spec.compute_consumed_memory_bytes_per_bank(ttnn.get_l1_alignment(ring.dev), ring.n)
    assert size == nbytes and ring.cursor + size <= ring.arena.size, f"arena full: {ring.cursor} + {size} > {ring.arena.size}"
    spans = ttnn.PerNodeMeshDeviceMemorySpan({S.COORD: ttnn.PerNodeDeviceLocalMemorySpan(
        {c: ttnn.NodeLocalSpan(ring.arena.base + ring.cursor, size) for c in ring.core_list})})
    ring.cursor += size
    v = ttnn.experimental_create_sram_tensor_view(ring.dev, spec, spans)
    ttnn.copy_host_to_device_tensor(host, v)
    return v


def dense(t, off, n):
    """n bfloat16 values stored densely `off` bytes into every core's scratch area t -> float tensor [cores, n]."""
    import numpy as np
    w = ttnn.to_torch(t).to(torch.int32).reshape(t.shape[1], -1).numpy().astype("<i4")
    u = np.frombuffer(w.tobytes(), dtype="<u2").reshape(w.shape[0], -1)[:, off // 2:off // 2 + n]
    return torch.from_numpy((u.astype(np.uint32) << 16).view(np.float32).copy())


class FusedLayer(S.SramLayer):
    def __init__(self, dev, ring, f, opts=None):
        self.lnf = bool((opts or {}).get("lnf"))
        if self.lnf:
            # layer norms fused into the matmuls that follow them: weights with the row mean removed (the mean
            # subtraction), the stream holds the true hidden state (no constant kept aside), so the three output
            # biases are added where they occur
            c = f["c"]
            zero = torch.zeros_like(c[0])
            b_fc2 = c[3] - c[2]
            f = dict(f, c=[zero, c[1] - c[0], c[2] - c[1], zero],
                     **{k: FU.center_rows(f[k]) for k in ("w_qkv", "w_cq", "w_fc1")})
        self.sattn = bool((opts or {}).get("sattn"))
        if self.sattn:
            # our self-attention program applies no scale: 1/sqrt(d) goes into the q columns ([q | k | v] per head).
            # A power of two, and a 16-column group of the 8-bit format never mixes q with k or v, so this is exact.
            sc = torch.tensor([D ** -0.5, 1.0, 1.0]).reshape(3, 1)
            scale_q = lambda t: (t.reshape(*t.shape[:-1], H, 3, D) * sc).reshape(t.shape)
            f = dict(f, w_qkv=scale_q(f["w_qkv"]), b_qkv=scale_q(f["b_qkv"]))
        super().__init__(dev, ring, f, opts)
        if self.lnf:
            self.b_fc2_host = b_fc2
            self.b_o, self.b_co, self.b_fc2 = (None,) * 3 if self.o.get("bias5") else (self.c[1], self.c[2], ring.vec(b_fc2))
            self.ones = ring._put(torch.ones(1, ring.n, 32, 32), (1, ring.n, 32, 32), S.BF16, ring.hs(32))
        assert self.o["split_fc2"] and self.o["h_dtype"] == S.BF16
        one = torch.zeros(1, ring.n, 32, 32)
        one[:, :, 0, 0] = 1.0                    # the "1.0" operand that adds a resident row vector inside the matmul
        if S.LOFI_B:
            # one pass: the biases behind the layer norms are two terms in rows 0 and 1 (sram_decoder.bias_terms);
            # every other vector added through this operand has zeros in row 1
            assert (opts or {}).get("merged"), "DL_MM_LOFI=1 is implemented in the merged layer program only"
            one[:, :, 0, 1] = 1.0
        self.one = ring._put(one, (1, ring.n, 32, 32), S.BF16, ring.hs(32))
        self.flags = tuple(x for x in str(self.o.get("fused_flags", "GELU_ROW,GMM_ROW_MOP")).split(",") if x)

    def _gmm(self, x, w, n, out=None, extras=(), act=None, ln=False):
        """out = x @ W + extras (optionally GELU); out=None allocates the output, out=s accumulates into the stream.
        ln=True: x is layer-normalised inside the same launch (W is stored centred for that)."""
        r = self.r
        self.ops += 1
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.TensorSpec([1, 1, 1, n], S.BF16, S.TILE, r.ws(n // r.n)), self.dev)
        desc = FU.gather_mm(self.dev, r.cores, r.core_list, x, self.w[w], out, fidelity=self.o["mm_fidelity"],
                            fp32=bool(self.o["mm_fp32"]), kernels=FU.OURS_LN if ln else FU.OURS, one=self.one,
                            extras=list(extras), activation=act, partials=False,
                            flags=tuple(f for f in self.flags if f != "GELU_ROW") if ln else self.flags,
                            ln=dict(eps=1e-5, ones=self.ones) if ln else None)
        ttnn.generic_op([x, self.w[w], out], desc)
        return out

    # -- cross attention on the attention ring (decoder option xattn=1) ---------------------------------------------
    def enable_xattn(self, aring, consts):
        """Keys/values of this layer's cross attention become residents of `aring` (20 cores, one head each); the
        attention itself runs there as one program that fetches the query from this layer's ring and writes the result
        back into the query's tiles. consts: xattn_consts(aring), shared by all layers."""
        zeros = lambda *shape: torch.zeros(*shape)
        self.ar, self.xc = aring, consts
        self.kt = aring._put(zeros(1, H, D, FU.XA_KEYS), (1, H, D, FU.XA_KEYS), S.BFP8, aring.hs(FU.XA_KEYS, D))
        self.vt = aring._put(zeros(1, H, FU.XA_KEYS, D), (1, H, FU.XA_KEYS, D), S.BFP8, aring.hs(D, FU.XA_KEYS))
        self.peers = [self.dev.worker_core_from_logical_core(c) for c in self.r.core_list]
        self.xrows = int(self.o.get("xattn_rows", 1))           # 4: the program with four score rows per tile
        if self.xrows == 4 and "qpad" not in consts:
            put = lambda host, dtype, w: aring._put(host, tuple(host.shape), dtype, aring.hs(w))
            consts.update(FU.xattn4_consts(put, H, S.S_ENC, ones2=consts["ones2"]))
        if self.sattn:
            # self-attention caches on the same ring (decoder option sattn=1); the scratch/constant tiles are shared
            if "mrow" not in consts:
                tile = lambda x: aring._put(x, (1, H, 32, 32), S.BF16, aring.hs(32))
                consts["mrow"], consts["ones"] = tile(zeros(1, H, 32, 32)), tile(torch.ones(1, H, 32, 32))
            T = FU.SA_T
            self.kcr = aring._put(zeros(1, H, D, T), (1, H, D, T), S.BF16, aring.hs(T, D))
            self.vcr = aring._put(zeros(1, H, T, D), (1, H, T, D), S.BF16, aring.hs(D, T))

    def _sattn(self, qkv, pos):
        """Self attention of this token on the attention ring: stores this position's key/value rows in the resident
        caches and writes the result into the q tiles of qkv (one launch instead of two cache updates + SDPA)."""
        assert getattr(self, "kcr", None) is not None, "sattn=1 needs xattn=1 (the attention ring)"
        self.ops += 1
        desc = FU.sattn(self.dev, self.ar, self.peers, qkv, self.kcr, self.vcr, self.xc["mrow"], self.xc["one"],
                        self.xc["ones"], pos, fidelity=self.o["at_fidelity"])
        ttnn.generic_op([self.kcr, self.vcr, pos, qkv], desc)

    def set_encoder(self, enc):
        if getattr(self, "ar", None) is None:
            return super().set_encoder(enc)
        f = self.f                                   # host algebra (test / host-encoder path)
        k = (enc @ f["w_ck"]).reshape(S.S_ENC, H, D).permute(1, 0, 2)
        v = (enc @ f["w_cv"] + f["b_cv"]).reshape(S.S_ENC, H, D).permute(1, 0, 2)
        kt = torch.zeros(1, H, D, FU.XA_KEYS)
        kt[0, :, :, :S.S_ENC] = k.transpose(1, 2) * D ** -0.5
        vv = torch.zeros(1, H, FU.XA_KEYS, D)
        vv[0, :, :S.S_ENC] = v
        for host, dst in ((kt, self.kt), (vv, self.vt)):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(host, dtype=S.BFP8, layout=S.TILE), dst)

    def _xattn(self, q):
        """q <- cross attention of q (in place, on this layer's ring; computed on the attention ring)."""
        self.ops += 1
        if self.xrows == 4:
            desc = FU.xattn4(self.dev, self.ar, self.peers, q, self.kt, self.vt, self.xc, fidelity=self.o["at_fidelity"])
        else:
            desc = FU.xattn(self.dev, self.ar, self.peers, q, self.kt, self.vt, self.xc["kbias"], self.xc["one"],
                            self.xc["ones2"], fidelity=self.o["at_fidelity"])
        ttnn.generic_op([self.kt, self.vt, q], desc)

    def _ln_mm(self, i, w, n, bias, act=None):
        """Layer norm i of the stream, then the matmul with weights w: two launches, or one with lnf."""
        if self.lnf:
            return self._gmm(self.s, w, n, extras=[bias], act=act, ln=True)
        y = self._ln(self.c[i])
        out = self._gmm(y, w, n, extras=[bias], act=act)
        ttnn.deallocate(y)
        return out

    def _acc_mm(self, x, w, bias=None):
        """stream += x @ W (+ the sublayer's output bias when the stream holds the true hidden state)."""
        s = self.s
        self._gmm(x, w, DM, out=s, extras=[s] + ([bias] if self.lnf and bias is not None else []))

    def step(self, s, pos):
        assert getattr(self, "partner", None) is None, \
            "DL_W40: the weights are rewritten for the merged layer programs; the per-op path would compute wrong values"
        r = self.r
        self.s = s
        vec = lambda t: r.view(t, (1, 1, 1, DM), r.ws(D))
        if self.lnf:
            return self._step_lnf(s, pos)
        # self attention
        y = self._ln(self.c[0])
        qkv = self._gmm(y, "w_qkv", 3 * DM, extras=[self.b_qkv])
        ttnn.deallocate(y)
        if self.sattn:
            self._sattn(qkv, pos)
            self._gmm(vec(qkv), "w_o", DM, out=s, extras=[s])          # the result is in the q tiles
            ttnn.deallocate(qkv)
        else:
            q, k, v = (r.heads(qkv, tile_offset=2 * j) for j in range(3))
            ttnn.experimental.paged_update_cache(self.kc, k, update_idxs_tensor=pos, page_table=None)
            ttnn.experimental.paged_update_cache(self.vc, v, update_idxs_tensor=pos, page_table=None)
            self.ops += 2
            a = self._attn(q, self.kc, self.vc, pos, self.self_pc)
            ttnn.deallocate(qkv)
            self._gmm(vec(a), "w_o", DM, out=s, extras=[s])
            ttnn.deallocate(a)
        # cross attention
        y = self._ln(self.c[1])
        q2 = self._gmm(y, "w_cq", DM, extras=[self.b_cq])
        ttnn.deallocate(y)
        if getattr(self, "ar", None) is not None:
            self._xattn(q2)
            self._gmm(q2, "w_co", DM, out=s, extras=[s])
            ttnn.deallocate(q2)
        else:
            a = self._attn(r.heads(q2), self.kx, self.vx, self.pos_x, self.cross_pc)
            ttnn.deallocate(q2)
            self._gmm(vec(a), "w_co", DM, out=s, extras=[s])
            ttnn.deallocate(a)
        # feed forward
        y = self._ln(self.c[2])
        h = self._gmm(y, "w_fc1", FF, extras=[self.b_fc1], act=FU.GELU)
        ttnn.deallocate(y)
        half = FF // 2
        for j, w in enumerate(("w_fc2a", "w_fc2b")):
            self._gmm(r.view(h, (1, 1, 1, half), r.ws(half // r.n), tile_offset=4 * j), w, DM, out=s, extras=[s])
        ttnn.deallocate(h)

    def _step_lnf(self, s, pos):
        """The same layer with the three layer norms fused into qkv / cross-q / fc1 (decoder option lnf=1)."""
        r = self.r
        vec = lambda t: r.view(t, (1, 1, 1, DM), r.ws(D))
        # self attention
        qkv = self._ln_mm(0, "w_qkv", 3 * DM, self.b_qkv)
        if self.sattn:
            self._sattn(qkv, pos)
            self._acc_mm(vec(qkv), "w_o", self.b_o)                     # the result is in the q tiles
            ttnn.deallocate(qkv)
        else:
            q, k, v = (r.heads(qkv, tile_offset=2 * j) for j in range(3))
            ttnn.experimental.paged_update_cache(self.kc, k, update_idxs_tensor=pos, page_table=None)
            ttnn.experimental.paged_update_cache(self.vc, v, update_idxs_tensor=pos, page_table=None)
            self.ops += 2
            a = self._attn(q, self.kc, self.vc, pos, self.self_pc)
            ttnn.deallocate(qkv)
            self._acc_mm(vec(a), "w_o", self.b_o)
            ttnn.deallocate(a)
        # cross attention
        q2 = self._ln_mm(1, "w_cq", DM, self.b_cq)
        if getattr(self, "ar", None) is not None:
            self._xattn(q2)
            self._acc_mm(q2, "w_co", self.b_co)
            ttnn.deallocate(q2)
        else:
            a = self._attn(r.heads(q2), self.kx, self.vx, self.pos_x, self.cross_pc)
            ttnn.deallocate(q2)
            self._acc_mm(vec(a), "w_co", self.b_co)
            ttnn.deallocate(a)
        # feed forward
        h = self._ln_mm(2, "w_fc1", FF, self.b_fc1, act=FU.GELU)
        half = FF // 2
        for j, w in enumerate(("w_fc2a", "w_fc2b")):
            self._acc_mm(r.view(h, (1, 1, 1, half), r.ws(half // r.n), tile_offset=4 * j), w, self.b_fc2 if j == 0 else None)
        ttnn.deallocate(h)

    # -- the whole layer as one program (decoder option merged=1) ----------------------------------------------------
    def enable_merged(self):
        """Scratch areas and constants of fused.layer_program: vectors travel as dense 1x32 tiles between the cores'
        scratch areas, one launch per layer."""
        assert self.lnf and self.sattn and getattr(self, "kcr", None) is not None and self.xrows == 4, \
            "merged=1 needs lnf=1 sattn=1 xattn=1 xattn_rows=4"
        r = self.r
        self.sc = raw_area(r, FU.DL["size"], FU.dl_init())
        if "asc" not in self.xc:
            self.xc["asc"] = raw_area(self.ar, FU.DA["size"], FU.da_init())
        eye = torch.eye(32).reshape(1, 1, 32, 32).expand(1, r.n, 32, 32).contiguous()
        self.ident = r._put(eye, (1, r.n, 32, 32), S.BFP8, r.hs(32))
        self.progs = {}

    def enable_w40(self, partner):
        """DL_W40 (fused.py): this layer and `partner` share fc1 (DL_W40=fc1) and q/k/v (DL_W40=1). Core i keeps the
        first half of its output tiles of this layer (fc1: 4 of 8, q/k/v: 3 of 6) and the second half of the partner's
        (same bytes as before); weights and biases are rewritten in place."""
        assert FU.W40 and self.o.get("lnp")
        self.partner = partner
        P = partner

        def mix(a, b, half):
            sh = lambda t: t.reshape(*t.shape[:-1], H, 2, half)
            return torch.stack([sh(a)[..., 0, :], sh(b)[..., 1, :]], -2).reshape(a.shape)

        for wk, bk, n, on in (("w_fc1", "b_fc1", FF, FU.W40_FC1), ("w_qkv", "b_qkv", 3 * DM, FU.W40_QKV)):
            if not on:
                continue
            half = n // H // 2
            w = mix(self.f[wk], P.f[wk], half)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(w.reshape(1, 1, DM, n).contiguous(), dtype=S.BFP8, layout=S.TILE),
                                            self.w[wk])
            if getattr(self, bk) is None:        # DL_BIAS5: the biases go into the strip (pack_bias)
                continue
            brow = lambda L: S.bias_terms(L.f[bk]) if bk in S.LOFI_B else L.f[bk]
            b = mix(brow(self), brow(P), half)
            m = 1 if b.dim() == 1 else b.shape[0]
            x = torch.zeros(1, 1, 32, n)
            x[0, 0, :m] = b
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(x[:, :, :m, :].contiguous(), dtype=S.BF16, layout=S.TILE),
                                            getattr(self, bk))

    def pack_bias(self, fin=None):
        """DL_BIAS5 (fused.py BPACK_ROWS): every bias this layer's cores add - as the layer's ring and as its partner's
        helpers (the halves enable_w40 stores) - in rows of one 5-tile bfloat16 strip per core; fin = (gamma, beta) of
        the final norm for the last layer. The same float32 values as the old tensors, rounded by the same conversion."""
        import types
        P, r, f = self.partner, self.r, self.f
        assert FU.W40_QKV and P is not None and self.lnf and not S.LOFI_B
        n = r.n
        mix = lambda a, b, half: torch.stack([a.reshape(H, 2, half)[:, 0], b.reshape(H, 2, half)[:, 1]], 1).reshape(-1)
        W = FU.BPACK_TILES * 32
        x = torch.zeros(32, n, W)
        put = lambda key, v: x.__setitem__((FU.BPACK_ROWS[key][0], slice(None),
                                            slice(32 * FU.BPACK_ROWS[key][1], 32 * FU.BPACK_ROWS[key][1] + v.numel() // n)),
                                           v.reshape(n, -1))
        for k, bk, nn in (("qkv", "b_qkv", 3 * DM), ("fc1", "b_fc1", FF)):
            half = nn // H // 2
            m = mix(f[bk], P.f[bk], half).reshape(n, 2, half)       # core i: [own first half | partner's second half]
            put(k, m[:, 0])
            put(k + "_h", m[:, 1])
        put("o", f["c"][1])
        put("cq", f["b_cq"])
        put("co", f["c"][2])
        put("fc2", self.b_fc2_host)
        if fin is not None:
            put("gamma", fin[0])
            put("beta", fin[1])
        if FU.BSEL:
            # the 1x32 selectors (fused.py DL_BSEL): selector k = the 64 bytes at 64 k of the strip's last tile (which no
            # bias CB covers), 1.0 at element k (byte 64 k + 2 k; 32x32 tile layout: face = byte // 512, 16 x 16 each)
            T = FU.BPACK_TILES - 1
            for k in range(16):
                b = 66 * k
                f_, w_ = divmod(b, 512)
                x[16 * (f_ // 2) + w_ // 32, :, 32 * T + 16 * (f_ % 2) + (w_ % 32) // 2] = 1.0
        jk = os.environ.get("DL_BIAS5_DBG", "")
        if jk in ("row0j", "row0j1", "row0j2"):    # diagnostic: finite junk in rows 1-31 / 1-15 / 16-31 of every tile
            g = torch.Generator().manual_seed(1)
            r0, r1 = dict(row0j=(1, 32), row0j1=(1, 16), row0j2=(16, 32))[jk]
            x[r0:r1] = torch.randn(r1 - r0, n, W, generator=g) * 0.1
        strip = r._put(x.reshape(1, 1, 32, n * W).contiguous(), (1, 1, 32, n * W), S.BF16, r.ws(W))
        nb = FU.BPACK_NB
        base = r.view(strip, (1, 1, 32, n * nb * 32), r.ws(nb * 32), tile_offset=-FU.BPACK_PRE)
        self.bpack = types.SimpleNamespace(strip=strip, base=base, nbytes=nb * 2048)

    def merged(self, pos, nxt=None, first=None, last=None, kv_only=False):
        """One token through this layer in one launch. The stream is taken from this ring's gather buffers (or, with
        first=dict(tok=, embed=, pembed=), built from the token) and left in the next layer's (nxt), or, with
        last=dict(gamma=, beta=, y=), normalised into y. kv_only=True (nxt, first, last None): only up to the
        self-attention key/value cache rows (fused.layer_program kv_only)."""
        key = (bool(kv_only), pos.buffer_address(), None if nxt is None else id(nxt),
               None if first is None else tuple(first[k].buffer_address() for k in ("tok", "embed", "pembed")),
               None if last is None else last["y"].buffer_address())
        if key not in self.progs:
            self.progs[key] = FU.layer_program(self.dev, self, pos, first=first, last=last, nxt=nxt,
                                               fidelity=self.o["mm_fidelity"], at_fidelity=self.o["at_fidelity"],
                                               debug=bool(self.o.get("dl_debug")), lnp=self.o.get("lnp") or False,
                                               kv_only=kv_only)
        self.ops += 1
        ttnn.generic_op([pos, self.sc] + ([last["y"]] if last is not None else []), self.progs[key])

    def area(self, name, n, core=0):
        """Debug: n dense values at DL[name] of one core's scratch area (ga with DA_TAGW: from the 160-byte slots)."""
        if name == "ga" and FU.TAGW:
            if FU.TAGW_MODE >= 2:          # 192-byte slots: the two tiles at 0 and 64 (DA_TAGW=2 / 3)
                return dense(self.sc, FU.DL["gat"], 20 * 96)[core].reshape(20, 96)[:, :64].reshape(-1)[:n]
            d = dense(self.sc, FU.DL["gat"], 20 * 80)[core].reshape(20, 80)
            return torch.cat([d[:, :32], d[:, 40:72]], 1).reshape(-1)[:n]
        return dense(self.sc, FU.DL[name], n)[core]
