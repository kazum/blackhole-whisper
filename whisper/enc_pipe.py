"""Per-utterance device work before the token loop as ONE trace: conv front end -> encoder (the installed
enc_variants variant) -> cross-attention keys/values of the 4 decoder layers in the layout of the resident views
(keys transposed, scaled by 1/8, frames padded to 1536, 8-bit; values padded, 8-bit). Used by SramWhisper.encode()
with enc_mode="trace" (sram_whisper.py --enc-mode trace).

Same numerics as the eager path in encode() (tt-metal's preprocess_encoder_inputs + the encoder trace +
calculate_key_values + transpose/multiply/pad/typecast): the contents of layer.kt / layer.vt were bit-identical on
150 ja + 150 en clips (enc_pipe_check.py) and the token ids on all 650 + 647 clips.
Differences in the op sequence (no numeric effect):
  - host="row" (default): the host rounds the features to bfloat16 with torch (same values as ttnn's conversion) and
    copies them row-major into a fixed device tensor; the trace tilizes them and starts at the device transpose;
  - the batch slice [0:1] and the one-element concat of the batch loop are left out (one clip);
  - no copy of the encoder output into a separate DRAM tensor; the K/V matmuls read it directly;
  - kv_l1=True: the encoder output is copied to L1 once for all 4 layers (calculate_key_values copies it per layer)
    and the K/V intermediates stay in L1 (tt-metal puts them in DRAM); only the 8 staged results are DRAM.
  - kv_mode="v2": the 1/8 is folded into the key weights (power of two: exact) instead of a multiply;
    "v1" = with the multiply, "v3" = separate K and V matmuls (NOT bit-identical: max diff 0.0156).
  - kv_mode="v4" (previous default, ENC_KV=v4): v2's weights, 4 ops per decoder layer instead of 10 (see _kv4; variants and what does
    not work: enc_pipe_kv.py / kv_probe.py, mode "f2e" there). Views bit-identical to v2 on 150 ja + 150 en clips,
    token ids on all 650 + 647.
  - kv_mode="v5" (environment ENC_KV=v5): v4's padded input and linear, then ONE program of ours per layer
    (enc_kv5.py) instead of the head op, where() and both typecasts: it transposes K, clears V's padded rows and
    packs both to bfloat8_b with bfp8_pack_precise (the packing ttnn.typecast does; without it ~11% of the values
    round differently). "v5t": the same program writing bfloat16 into L1, followed by the stock typecasts.
    kv_mode=None (default): ENC_KV, else v5.
"""
import os
import torch
import ttnn

_DBG = os.environ.get("ENC_PIPE_DEBUG")


def _dbg(msg):
    if _DBG:
        ttnn.synchronize_device(_DBG_DEV[0]) if _DBG == "sync" and _DBG_DEV else None
        print("ENC_PIPE", msg, flush=True)


_DBG_DEV = []
HOOK = None          # profiling (pipe_probe.py --profile): HOOK(name, fn) runs fn and returns its result


def _r(name, fn):
    return fn() if HOOK is None else HOOK(name, fn)


from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG


class EncPipe:
    def __init__(self, w, kv_l1=True, kv_mode=None, copies_trace=True, host="row"):
        """w: SramWhisper (dev, cfg, params, mapper, dec). kv_mode: "v1" = the eager sequence of encode(), "v2" = the
        default before 2026-12-12 (late); None = environment ENC_KV (default v5; v4 = the previous sequence)."""
        kv_mode = kv_mode or os.environ.get("ENC_KV", "v5")
        self.w, self.dev, self.cfg, self.host = w, w.dev, w.cfg, host
        self.kv_l1, self.kv_mode, self.copies_trace = kv_l1, kv_mode, copies_trace
        self.tin = None            # device tensor holding the features (bfloat16, tile layout, [1, 1, 128, 3000])
        self.tid = None            # the trace
        self.staged = None         # [(DRAM result, SRAM view)] written by the trace
        self.ctid = None           # trace of the 8 copies into the views (after the arena restore)
        # FE_SHORT=1 (default): the conv front end on the first m frames only (m = the smallest of FE_BUCKETS that is
        # >= the clip's FastLogMel frame count n; all 3000 when there is none), the 1500 positions rebuilt by one
        # program of ours (fe_short.py) into the fixed tensor F; front end + rebuild as one trace per length, the
        # encoder + K/V as one trace reading F. FE_SHORT=0: the single trace as before.
        self.short = os.environ.get("FE_SHORT", "1") != "0"
        self.next_m = 3000         # input length for the next run() (set by host_features)
        self.fe_log = []           # STAGE_SYNC=1: (m, front-end ms) per utterance
        if self.short:
            import types, fe_short
            assert host == "row", "FE_SHORT=1 needs host=row"
            self.fe_short, self.buckets = fe_short, fe_short.buckets_from_env()
            pe = w.params.encoder
            assert isinstance(pe.conv1.weight, torch.Tensor), "EncPipe(FE_SHORT=1) must be made before the front end ran"
            ns = types.SimpleNamespace
            # a separate set of conv weights per length (tt-metal prepares them for one input shape); 3000 uses the model's
            self.fparams = {m: ns(conv1=ns(weight=pe.conv1.weight.clone(), bias=pe.conv1.bias.clone()),
                                  conv2=ns(weight=pe.conv2.weight.clone(), bias=pe.conv2.bias.clone())) for m in self.buckets}
            self.fparams[3000] = pe
            self.tins, self.F, self.ftid, self.fcache = {}, None, {}, {}

    # ---- host side ------------------------------------------------------------------------------------------------
    def host_features(self, feats, n=None):
        """n: FastLogMel's number of computed frames for this clip (None: unknown / no constant tail) - picks the
        front end's input length with FE_SHORT=1."""
        if self.short:
            m = self.fe_short.pick(self.buckets, n) or 3000
            self.next_m = m
            if m != 3000:
                feats = feats[:, :, :m]
        return self._host_features(feats)

    def _host_features(self, feats):
        """feats: torch [1, 128, 3000] float32 -> host ttnn tensor with the bfloat16 values preprocess_encoder_inputs
        produces. host="f32": ttnn's float32 -> bfloat16 tile conversion as there (0.6 ms); "bf16": torch rounds to
        bfloat16 (round to nearest even, as ttnn; checked equal) and ttnn tilizes (0.1 ms); "row": torch rounds, the
        tensor goes row-major and the trace tilizes it on the device (0.02 ms on the host)."""
        x = feats.unsqueeze(1)
        if self.host == "f32":
            return ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.w.mapper)
        lay = ttnn.ROW_MAJOR_LAYOUT if self.host == "row" else ttnn.TILE_LAYOUT
        return ttnn.from_torch(x.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=lay, mesh_mapper=self.w.mapper)

    # ---- device body ----------------------------------------------------------------------------------------------
    def front_end(self, x, p=None):
        """tt-metal's preprocess_encoder_inputs from the device transpose on (batch 1). p: conv weights (default the model's)"""
        cfg, p = self.cfg, (p if p is not None else self.w.params.encoder)
        n = x.shape[-1]
        if x.layout != ttnn.TILE_LAYOUT:
            x = ttnn.to_layout(x, ttnn.TILE_LAYOUT)
        x = ttnn.transpose(x, -1, -2)
        c1cfg, ccfg = F.get_conv_configs(self.dev)
        splits, ch = F.prepare_conv_weights(cfg, p, weights_mesh_mapper=self.w.mapper)
        e, [wd, bd] = ttnn.conv1d(input_tensor=x, weight_tensor=p.conv1.weight, bias_tensor=p.conv1.bias, device=self.dev,
                                  in_channels=cfg.num_mel_bins, out_channels=cfg.d_model, batch_size=1, input_length=n,
                                  kernel_size=3, stride=1, padding=1, dilation=1, groups=1, dtype=ttnn.bfloat16,
                                  conv_config=c1cfg, compute_config=ccfg, return_weights_and_bias=True)
        p.conv1.weight, p.conv1.bias = wd, bd
        e = ttnn.gelu(e)
        e = ttnn.sharded_to_interleaved(e)
        outs = []
        for i in range(splits):
            o, [wd, bd] = ttnn.conv1d(input_tensor=e, weight_tensor=p.conv2.weight[i], bias_tensor=p.conv2.bias[i],
                                      device=self.dev, in_channels=cfg.d_model, out_channels=ch, batch_size=1,
                                      input_length=n, kernel_size=3, stride=2, padding=1, dilation=1, groups=1,
                                      dtype=ttnn.bfloat16, compute_config=ccfg, return_weights_and_bias=True)
            p.conv2.weight[i], p.conv2.bias[i] = wd, bd
            outs.append(ttnn.sharded_to_interleaved(o))
        e = ttnn.concat(outs, dim=3)
        e = ttnn.gelu(e)
        return ttnn.squeeze(e, 0)

    def _kv_weights(self, i):
        """per decoder layer: (Wk/8 | Wv) fused [1280, 2560] with its bias ("v2"), or the separate halves ("v3")
        as device tensors of the original dtype. 1/8 is a power of two: the scaled weights are exact and the
        matmul result is exactly the unscaled one / 8 (barring underflow)."""
        key = (i, "v2" if self.kv_mode in ("v2", "v4", "v5", "v5t") else self.kv_mode)     # (v2, v4, v5*: the same tensors)
        if key not in self._wcache:
            pa = self.w.params.decoder.layers[i].encoder_attn
            wt, b = pa.key_value.weight, pa.key_value.bias
            W = ttnn.to_torch(wt).float().reshape(wt.shape[-2], wt.shape[-1])
            B = ttnn.to_torch(b).float().reshape(-1)[:W.shape[1]]
            d = W.shape[1] // 2
            assert float(B[:d].abs().max()) == 0.0          # k_proj has no bias
            W = W.clone(); W[:, :d] *= 0.125
            mk = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.dev, mesh_mapper=self.w.mapper)
            if self.kv_mode in ("v2", "v4", "v5", "v5t"):
                self._wcache[key] = (mk(W, wt.dtype), mk(B.reshape(1, -1), b.dtype))
            else:
                self._wcache[key] = (mk(W[:, :d].contiguous(), wt.dtype), mk(W[:, d:].contiguous(), wt.dtype),
                                     mk(B[d:].reshape(1, -1).contiguous(), b.dtype))
        return self._wcache[key]

    def kv(self, enc):
        """cross-attention K/V of every decoder layer -> [(DRAM result, SRAM view)]
        kv_mode v1: tt-metal's calculate_key_values + transpose, x 1/8, pad, typecast (as the eager encode());
                v2: 1/8 folded into the key weights (no multiply);
                v3: v2 with separate K and V matmuls (no slicing of the fused output)."""
        from sram_decoder import S_PAD, S_ENC, D, H
        cfg, M = self.cfg, (L1 if self.kv_l1 else DRAM)
        staged = []
        if self.kv_mode == "none":                       # timing only: no K/V (the decoder would see stale K/V)
            return staged
        if not hasattr(self, "_wcache"):
            self._wcache = {}
        if self.kv_mode == "v4":
            return self._kv4(enc)
        if self.kv_mode in ("v5", "v5t"):
            return self._kv5(enc)
        src = _r("enc_to_l1", lambda: ttnn.to_memory_config(enc, L1)) if self.kv_l1 else None
        cg = ttnn.CoreGrid(y=self.dev.compute_with_storage_grid_size().y, x=self.dev.compute_with_storage_grid_size().x)
        pad = S_PAD - S_ENC
        heads = lambda t: ttnn.experimental.nlp_create_qkv_heads(t, memory_config=M, num_heads=H, num_kv_heads=0)[0]
        for i, layer in enumerate(self.w.dec.layers):
            pa = self.w.params.decoder.layers[i].encoder_attn
            if self.kv_mode == "v3":
                wk, wv, bv = self._kv_weights(i)
                k0 = _r("k_linear", lambda: ttnn.linear(src, wk, core_grid=cg, memory_config=L1))
                v0 = _r("v_linear", lambda: ttnn.linear(src, wv, bias=bv, core_grid=cg, memory_config=L1))
                k0, v0 = F.unsqueeze_to_4D_at_dim_1(k0), F.unsqueeze_to_4D_at_dim_1(v0)
                k = _r("k_heads", lambda: heads(k0)); v = _r("v_heads", lambda: heads(v0))
                ttnn.deallocate(k0); ttnn.deallocate(v0)
            elif self.kv_l1:
                wkv, bkv = (pa.key_value.weight, pa.key_value.bias) if self.kv_mode == "v1" else self._kv_weights(i)
                fkv = _r("kv_linear", lambda: ttnn.linear(src, wkv, bias=bkv, core_grid=cg, memory_config=L1))
                fkv = F.unsqueeze_to_4D_at_dim_1(fkv)
                k0 = _r("k_slice", lambda: fkv[:, :, :, :cfg.d_model])
                v0 = _r("v_slice", lambda: fkv[:, :, :, cfg.d_model:])
                ttnn.deallocate(fkv)
                k = _r("k_heads", lambda: heads(k0)); v = _r("v_heads", lambda: heads(v0))
                ttnn.deallocate(k0); ttnn.deallocate(v0)
            else:
                k, v = F.calculate_key_values(cfg, enc, parameters=pa)
            kt = _r("k_transpose", lambda: ttnn.transpose(k, -2, -1, memory_config=M))
            if self.kv_mode == "v1":
                kt2 = _r("k_mul_1/8", lambda: ttnn.multiply(kt, D ** -0.5, memory_config=M))
                ttnn.deallocate(kt)
            else:
                kt2 = kt
            kt3 = _r("k_pad", lambda: ttnn.pad(kt2, [(0, 0), (0, 0), (0, 0), (0, pad)], 0.0, memory_config=M))
            v3 = _r("v_pad", lambda: ttnn.pad(v, [(0, 0), (0, 0), (0, pad), (0, 0)], 0.0, memory_config=M))
            for t in (kt2, k, v):
                ttnn.deallocate(t)
            for nm, s, dst in (("k_typecast", kt3, layer.kt), ("v_typecast", v3, layer.vt)):
                y = _r(nm, lambda: ttnn.typecast(s, dst.dtype, memory_config=DRAM) if s.dtype != dst.dtype else ttnn.to_memory_config(s, DRAM))
                ttnn.deallocate(s)
                staged.append((y, dst))
        if src is not None:
            ttnn.deallocate(src)
        return staged

    def _kv4(self, enc):
        """kv_mode v4: the encoder output is padded to 1536 frames once (instead of the copy to L1); per decoder
        layer: the fused linear, ONE head op that returns the keys transposed and the values (it wants a query
        input: a constant one-head tensor of zeros), typecast of the keys (their padded frames are exact zeros: no
        key bias), the values' padded rows (they hold the bias) set to zero with where(mask) and their typecast.
        The rounding to 8 bits stays with typecast - ops writing 8-bit themselves round differently."""
        from sram_decoder import S_PAD, S_ENC, D, H
        pad = S_PAD - S_ENC
        if "v4" not in self._wcache:                     # constants (made in the warm-up call, outside the trace)
            mk = lambda x: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev,
                                           memory_config=DRAM, mesh_mapper=self.w.mapper)
            self._wcache["v4"] = (mk(torch.zeros(1, 1, S_PAD, D)),
                                  mk(torch.cat([torch.ones(1, 1, S_ENC, D), torch.zeros(1, 1, pad, D)], dim=2)))
        q0, mask = self._wcache["v4"]
        g = self.dev.compute_with_storage_grid_size()
        cg = ttnn.CoreGrid(y=g.y, x=g.x)
        src = _r("enc_pad", lambda: ttnn.pad(enc, [(0, pad), (0, 0)], 0.0, memory_config=L1))
        staged = []
        for i, layer in enumerate(self.w.dec.layers):
            wkv, bkv = self._kv_weights(i)
            f = _r("kv_linear", lambda: F.unsqueeze_to_4D_at_dim_1(ttnn.linear(src, wkv, bias=bkv, core_grid=cg, memory_config=L1)))
            q, k, v = _r("kv_heads", lambda: ttnn.experimental.nlp_create_qkv_heads(
                q0, f, num_heads=1, num_kv_heads=H, transpose_k_heads=True, memory_config=L1))
            ttnn.deallocate(q); ttnn.deallocate(f)
            yk = _r("k_typecast", lambda: ttnn.typecast(k, layer.kt.dtype, memory_config=DRAM))
            vz = _r("v_clear", lambda: ttnn.where(mask, v, 0.0, memory_config=L1))
            yv = _r("v_typecast", lambda: ttnn.typecast(vz, layer.vt.dtype, memory_config=DRAM))
            for t in (k, v, vz):
                ttnn.deallocate(t)
            staged += [(yk, layer.kt), (yv, layer.vt)]
        ttnn.deallocate(src)
        return staged

    def _kv5(self, enc):
        """kv_mode v5 (ENC_KV=v5): v4's padded input and fused linear; then ONE program of ours (enc_kv5.py) instead of
        the head op, the values' clear and both typecasts: keys transposed, values with their padded rows cleared,
        both packed to bfloat8_b by the packer, written to the two DRAM results."""
        from sram_decoder import S_PAD, S_ENC, D, H
        import enc_kv5
        t = self.kv_mode == "v5t"           # v5t: the program writes bfloat16 into L1, the stock typecasts round
        if self.kv_mode not in self._wcache:
            self._wcache[self.kv_mode] = enc_kv5.KV5(self.dev, S_ENC, S_PAD, H, D, out=ttnn.bfloat16 if t else ttnn.bfloat8_b)
        prog = self._wcache[self.kv_mode]
        pad = S_PAD - S_ENC
        g = self.dev.compute_with_storage_grid_size()
        cg = ttnn.CoreGrid(y=g.y, x=g.x)
        src = _r("enc_pad", lambda: ttnn.pad(enc, [(0, pad), (0, 0)], 0.0, memory_config=L1))
        staged = []
        for i, layer in enumerate(self.w.dec.layers):
            assert layer.kt.dtype == layer.vt.dtype == ttnn.bfloat8_b or t
            assert list(layer.kt.shape) == list(prog.k_spec.shape) and list(layer.vt.shape) == list(prog.v_spec.shape)
            wkv, bkv = self._kv_weights(i)
            f = _r("kv_linear", lambda: F.unsqueeze_to_4D_at_dim_1(ttnn.linear(src, wkv, bias=bkv, core_grid=cg, memory_config=L1)))
            yk, yv = _r("kv5", lambda: prog(f))
            ttnn.deallocate(f)
            if t:
                k, v = yk, yv
                yk = _r("k_typecast", lambda: ttnn.typecast(k, layer.kt.dtype, memory_config=DRAM))
                yv = _r("v_typecast", lambda: ttnn.typecast(v, layer.vt.dtype, memory_config=DRAM))
                ttnn.deallocate(k); ttnn.deallocate(v)
            staged += [(yk, layer.kt), (yv, layer.vt)]
        ttnn.deallocate(src)
        return staged

    def body(self):
        _dbg("front end")
        emb = self.front_end(self.tin)
        if getattr(self, "tap", None) is not None:      # check scripts only (fe_check.py): the encoder's input, copied out
            ttnn.copy(emb, self.tap)
        _dbg("encoder")
        enc = F.encoder(self.cfg, inputs_embeds=emb, parameters=self.w.params.encoder)
        ttnn.deallocate(emb)
        _dbg("kv")
        staged = self.kv(enc)
        _dbg("body done")
        ttnn.deallocate(enc)
        return staged

    # ---- FE_SHORT=1 ------------------------------------------------------------------------------------------------
    def front_into_F(self, m):
        """front end on tins[m] -> F (fe_fill for m < 3000, a copy for 3000)"""
        e = self.front_end(self.tins[m], self.fparams[m])
        if m == 3000:
            ttnn.copy(e, self.F)
        else:
            self.fe_short.fill(self.dev, e, self.F, self.fcache)
        ttnn.deallocate(e)

    def body_F(self):
        enc = F.encoder(self.cfg, inputs_embeds=self.F, parameters=self.w.params.encoder)
        if getattr(self, "etap", None) is not None:     # check scripts only (enc_eq_check.py): the encoder's output, copied out
            if isinstance(self.etap, str):             # "auto": allocated at the first (eager, uncaptured) call
                assert self.tid is None
                self.etap = ttnn.allocate_tensor_on_device(ttnn.TensorSpec(list(enc.shape), enc.dtype, ttnn.TILE_LAYOUT, DRAM), self.dev)
            e = ttnn.to_memory_config(enc, DRAM) if enc.is_sharded() else enc
            ttnn.copy(e, self.etap)
            if e is not enc:
                ttnn.deallocate(e)
        staged = self.kv(enc)
        ttnn.deallocate(enc)
        return staged

    def run_short(self, host):
        m = self.next_m
        if self.tid is None:
            # everything that lives across utterances first (tensors allocated after a capture are not safe from the
            # traces' temporaries): F, one input tensor per length, then eager runs (compile; conv weights prepared)
            self.F = ttnn.allocate_tensor_on_device(ttnn.TensorSpec([1, 1500, self.cfg.d_model], ttnn.bfloat16, ttnn.TILE_LAYOUT, DRAM), self.dev)
            for mm in self.buckets + [3000]:
                self.tins[mm] = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.cfg.num_mel_bins, mm]), ttnn.bfloat16,
                                                               ttnn.ROW_MAJOR_LAYOUT, self.dev, DRAM)
            ttnn.copy_host_to_device_tensor(host, self.tins[m])
            for mm in self.buckets + [3000]:
                if mm != m:
                    self.front_into_F(mm)
            self.front_into_F(m)
            for y, _ in self.body_F():
                ttnn.deallocate(y)
            ttnn.synchronize_device(self.dev)
            for mm in self.buckets + [3000]:
                self.ftid[mm] = ttnn.begin_trace_capture(self.dev, cq_id=0)
                self.front_into_F(mm)
                ttnn.end_trace_capture(self.dev, self.ftid[mm], cq_id=0)
            self.tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self.staged = self.body_F()
            ttnn.end_trace_capture(self.dev, self.tid, cq_id=0)
        ttnn.copy_host_to_device_tensor(host, self.tins[m])
        if os.environ.get("STAGE_SYNC", "0") != "0":
            import time
            ttnn.synchronize_device(self.dev)
            t0 = time.perf_counter()
            ttnn.execute_trace(self.dev, self.ftid[m], cq_id=0, blocking=True)
            self.fe_log.append((m, (time.perf_counter() - t0) * 1e3))
        else:
            ttnn.execute_trace(self.dev, self.ftid[m], cq_id=0, blocking=False)
        ttnn.execute_trace(self.dev, self.tid, cq_id=0, blocking=False)

    # ---- per utterance ----------------------------------------------------------------------------------------------
    def run(self, host):
        """host: host_features(...). Runs the trace (captured on the first call; the SRAM must be released).
        Returns nothing; the staged K/V are in self.staged until copies()."""
        if self.short:
            return self.run_short(host)
        if self.tin is None:
            self.tin = ttnn.allocate_tensor_on_device(host.spec, self.dev) if hasattr(host, "spec") else \
                ttnn.allocate_tensor_on_device(ttnn.Shape(list(host.shape)), host.dtype, host.layout, self.dev, DRAM)
        ttnn.copy_host_to_device_tensor(host, self.tin)
        if self.tid is None:
            _DBG_DEV[:] = [self.dev]
            _dbg("warm-up body")
            for y, _ in self.body():                  # warm-up: compiles, conv weights to the device
                ttnn.deallocate(y)
            ttnn.synchronize_device(self.dev)
            _dbg("capture")
            self.tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self.staged = self.body()
            ttnn.end_trace_capture(self.dev, self.tid, cq_id=0)
            _dbg("captured")
        ttnn.execute_trace(self.dev, self.tid, cq_id=0, blocking=False)

    def copies(self):
        """staged K/V -> the resident views (after the arena restore)"""
        if not self.copies_trace:
            for src, dst in self.staged:
                ttnn.copy(src, dst)
            return
        if self.ctid is None:
            for src, dst in self.staged:
                ttnn.copy(src, dst)
            ttnn.synchronize_device(self.dev)
            self.ctid = ttnn.begin_trace_capture(self.dev, cq_id=0)
            for src, dst in self.staged:
                ttnn.copy(src, dst)
            ttnn.end_trace_capture(self.dev, self.ctid, cq_id=0)
        ttnn.execute_trace(self.dev, self.ctid, cq_id=0, blocking=False)
