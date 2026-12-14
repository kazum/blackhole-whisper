"""Faster variants of EncPipe.kv() (cross-attention K/V of the 4 decoder layers). Experimental; kv_probe.py times them
and checks the 8 staged tensors bit for bit against kv_mode "v2".

Modes (all use v2's fused [Wk/8 | Wv] weights; "v1"/"v2"/"v3" fall through to EncPipe.kv). Times = K/V trace of the
4 layers, kv_probe.py, same session as v2 = 0.558 ms; "identical" = all 8 tensors bitwise equal to v2 (clip f0000).
  f1   linear -> ONE nlp_create_qkv_heads (num_heads=0) -> ...: refused (TT_FATAL num_q_heads > 0)
  f1q  linear -> ONE nlp_create_qkv_heads(dummy 1-head Q, fused KV) giving K transposed + V -> pad K, pad V ->
       2 typecasts (replaces 2 slices + 2 head ops + 1 transpose). 0.469 ms, identical.
  f2*  encoder output padded to 1536 frames once (replaces the L1 copy): K comes out of the head op already padded
       (zero rows x W = 0; k has no bias) -> K typecast; V rows 1500.. hold the bias and are cleared:
       f2c add -bias there (bf16) + typecast   0.446 ms, identical
       f2d multiply by a 0/1 row mask + typecast 0.447 ms, identical
       f2e ttnn.where(mask, v, 0) + typecast   0.445 ms, identical   <- recommended
       f2m/f2a: the clear op writes bfloat8_b itself (no typecast): 0.41 ms, NOT identical (V max diff 0.031)
  f3*  f2 with the head op writing K into a preallocated bfloat8_b DRAM tensor: the op ignores the dtype (garbage
       K, and it overruns the buffer: V got corrupted too). Do not use.
  t*   K^T = (Wk/8)^T x enc^T directly + separate V linear: 0.48 / 0.46 ms, NOT identical (K max diff 0.023)
  b*   batched: one linear for the 4 layers ([K0..K3 | V0..V3], N=10240), one head op (80 kv heads), one K typecast,
       one V clear, then 8 slices: 0.49 ms, identical (slower than f2)
self.prog: explicit MatmulMultiCoreReuseMultiCastProgramConfig for the linear; only in0_block_w=4 is identical
(the default), and no grid/subblock choice beats the default by more than noise (~0.44 ms).
"""
import torch
import ttnn
import enc_pipe as EP
from enc_pipe import _r, L1, DRAM
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

BFP8 = ttnn.bfloat8_b


class EncPipeKV(EP.EncPipe):
    def __init__(self, w, kv_mode="f2a", heads_l1=True, **kw):
        super().__init__(w, kv_mode=kv_mode, **kw)
        self.heads_l1 = heads_l1
        self.prog = None             # optional program_config for the linear(s)
        self._c = {}

    # ---- constants (built in the warm-up call, outside the trace) -------------------------------------------------
    def _const(self, key, mk):
        if key not in self._c:
            self._c[key] = mk()
        return self._c[key]

    def _dev(self, x, dt=ttnn.bfloat16, mem=DRAM):
        return ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=mem,
                               mesh_mapper=self.w.mapper)

    def _vbias(self, i):
        """v bias of layer i as torch float [1280] (bias of the fused v2 weights, second half)"""
        pa = self.w.params.decoder.layers[i].encoder_attn
        b = pa.key_value.bias
        B = ttnn.to_torch(b).float().reshape(-1)
        d = B.shape[0] // 2
        return B[d:2 * d]

    def _wbatch(self):
        """[1280, 10240] = [K0/8 K1/8 K2/8 K3/8 | V0 V1 V2 V3] and its bias (zeros for K)"""
        def mk():
            Ws, Bs = [], []
            n = len(self.w.dec.layers)
            for i in range(n):
                wkv, bkv = self._w2(i)
                Ws.append(ttnn.to_torch(wkv).float().reshape(wkv.shape[-2], wkv.shape[-1]))
                Bs.append(ttnn.to_torch(bkv).float().reshape(-1)[:Ws[-1].shape[1]])
            d = Ws[0].shape[1] // 2
            W = torch.cat([x[:, :d] for x in Ws] + [x[:, d:] for x in Ws], dim=1)
            B = torch.cat([x[:d] for x in Bs] + [x[d:] for x in Bs])
            wkv, bkv = self._w2(0)
            return self._dev(W, wkv.dtype), self._dev(B.reshape(1, -1), bkv.dtype)
        return self._const("wbatch", mk)

    def _w2(self, i):
        """v2's fused weights of layer i (EncPipe._kv_weights keys on self.kv_mode)"""
        m, self.kv_mode = self.kv_mode, "v2"
        try:
            return self._kv_weights(i)
        finally:
            self.kv_mode = m

    # ---- body -------------------------------------------------------------------------------------------------------
    def kv(self, enc):
        if self.kv_mode in ("v1", "v2", "v3", "none"):
            return super().kv(enc)
        from sram_decoder import S_PAD, S_ENC, D, H
        if not hasattr(self, "_wcache"):
            self._wcache = {}
        mode = self.kv_mode
        HM = L1 if self.heads_l1 else DRAM
        g = self.dev.compute_with_storage_grid_size()
        cg = ttnn.CoreGrid(y=g.y, x=g.x)
        pad = S_PAD - S_ENC
        lin = lambda x, wt, b: ttnn.linear(x, wt, bias=b, memory_config=L1,
                                          **({"program_config": self.prog} if self.prog is not None else {"core_grid": cg}))
        layers = self.w.dec.layers
        staged = []
        padded = mode[:2] in ("f2", "f3") or mode[0] in "bt"
        if padded:
            src = _r("enc_pad", lambda: ttnn.pad(enc, [(0, pad), (0, 0)], 0.0, memory_config=L1))
        else:
            src = _r("enc_to_l1", lambda: ttnn.to_memory_config(enc, L1))

        def heads(f, nkv):
            if mode.startswith("f3"):  # preallocated outputs: K written as bfloat8_b to DRAM by the head op
                S = f.shape[-2]
                q = self._const(("q", S), lambda: self._dev(torch.zeros(1, 1, S, D), mem=L1))
                al = lambda shp, dt, mem: ttnn.allocate_tensor_on_device(ttnn.Shape(shp), dt, ttnn.TILE_LAYOUT, self.dev, mem)
                outs = [al([1, 1, S, D], ttnn.bfloat16, L1), al([1, nkv, D, S], BFP8, DRAM), al([1, nkv, S, D], ttnn.bfloat16, HM)]
                qq, k, v = ttnn.experimental.nlp_create_qkv_heads(q, f, num_heads=1, num_kv_heads=nkv,
                                                                  transpose_k_heads=True, output_tensors=outs)
                ttnn.deallocate(qq)
                return k, v
            if mode != "f1":           # num_heads=0 is refused (TT_FATAL num_q_heads > 0): dummy 1-head Q
                q = self._const(("q", f.shape[-2]), lambda: self._dev(torch.zeros(1, 1, f.shape[-2], D), mem=L1))
                _, k, v = ttnn.experimental.nlp_create_qkv_heads(q, f, num_heads=1, num_kv_heads=nkv,
                                                                 transpose_k_heads=True, memory_config=HM)
                return k, v
            _, k, v = ttnn.experimental.nlp_create_qkv_heads(f, num_heads=0, num_kv_heads=nkv,
                                                             transpose_k_heads=True, memory_config=HM)
            return k, v

        def vclear(v, key, bias_fn):
            """v [1, h, 1536, 64] bf16 with bias rows at 1500.. -> bfloat8_b DRAM with those rows 0"""
            h = v.shape[1]
            # one op writing bfloat8_b (m, w, a: NOT bit-identical, the binary op's bf8 packing differs from
            # typecast on ~11 % of the V values) or a bf16 clear + the same typecast as v2 (d, e, c)
            one = mode[-1] in "mwa"
            kw = dict(dtype=BFP8, memory_config=DRAM) if one else dict(memory_config=HM)
            if mode[-1] in "mdwe":
                m = self._const("mask", lambda: self._dev(
                    torch.cat([torch.ones(1, 1, S_ENC, D), torch.zeros(1, 1, pad, D)], dim=2)))
                if mode[-1] in "md":
                    y = ttnn.multiply(v, m, **kw)
                else:
                    y = ttnn.where(m, v, 0.0, **({"memory_config": DRAM} if one else kw))
                    if one:
                        y = ttnn.typecast(y, BFP8, memory_config=DRAM)
            else:
                def mk():
                    c = torch.zeros(1, h, S_PAD, D)
                    c[:, :, S_ENC:, :] = -bias_fn().reshape(1, h, 1, D)
                    return self._dev(c)
                c = self._const(("negb", key), mk)
                y = ttnn.add(v, c, **kw)
            if one:
                return y
            y8 = ttnn.typecast(y, BFP8, memory_config=DRAM)
            ttnn.deallocate(y)
            return y8

        if mode.startswith("t"):
            # K^T computed directly: (Wk/8)^T [1280, 1280] (bf16: the bfp8 weight values exactly) x enc_pad^T
            # [1280, 1536] -> [1280, 1536] = [20, 64, 1536]; V by its own linear + V-only head op.
            # t2*: then the usual typecast; t3*: the K^T matmul writes bfloat8_b itself.
            srcT = _r("enc_T", lambda: ttnn.transpose(src, -2, -1, memory_config=L1))

            def wt(i):
                def mk():
                    wkv, bkv = self._w2(i)
                    W = ttnn.to_torch(wkv).float().reshape(wkv.shape[-2], wkv.shape[-1])
                    Bv = ttnn.to_torch(bkv).float().reshape(-1)[:W.shape[1]]
                    d = W.shape[1] // 2
                    return (self._dev(W[:, :d].t().contiguous().reshape(1, 1, d, W.shape[0])),
                            self._dev(torch.zeros(1, S_PAD), bkv.dtype),
                            self._dev(W[:, d:].contiguous(), wkv.dtype), self._dev(Bv[d:].reshape(1, -1), bkv.dtype))
                return self._const(("wt", i), mk)
            for i, layer in enumerate(layers):
                wkt, zb, wv, bv = wt(i)
                kdt = dict(dtype=BFP8, memory_config=DRAM) if mode.startswith("t3") else dict(memory_config=L1)
                kt = _r("kT_linear", lambda: ttnn.linear(wkt, srcT, bias=zb, core_grid=cg, **kdt))
                kt = ttnn.reshape(kt, [1, H, D, S_PAD])
                if kt.dtype != BFP8:
                    yk = _r("k_typecast", lambda: ttnn.typecast(kt, BFP8, memory_config=DRAM))
                    ttnn.deallocate(kt)
                else:
                    yk = kt
                v0 = _r("v_linear", lambda: F.unsqueeze_to_4D_at_dim_1(lin(src, wv, bv)))
                v = _r("v_heads", lambda: ttnn.experimental.nlp_create_qkv_heads(v0, memory_config=HM, num_heads=H, num_kv_heads=0)[0])
                ttnn.deallocate(v0)
                yv = _r("v_clear", lambda: vclear(v, i, lambda: self._vbias(i)))
                ttnn.deallocate(v)
                staged += [(yk, layer.kt), (yv, layer.vt)]
            ttnn.deallocate(srcT); ttnn.deallocate(src)
            return staged

        if mode.startswith("b"):
            n = len(layers)
            wkv, bkv = self._wbatch()
            f = _r("kv_linear_all", lambda: F.unsqueeze_to_4D_at_dim_1(lin(src, wkv, bkv)))
            ttnn.deallocate(src)
            k, v = _r("heads_all", lambda: heads(f, n * H))
            ttnn.deallocate(f)
            k8 = _r("k_typecast_all", lambda: ttnn.typecast(k, BFP8, memory_config=L1))
            ttnn.deallocate(k)
            v8 = _r("v_clear_all", lambda: vclear(v, "all", lambda: torch.cat([self._vbias(i) for i in range(n)])))
            ttnn.deallocate(v)
            # v8 is DRAM from vclear; move to L1? slices write the DRAM results
            for i, layer in enumerate(layers):
                yk = _r("k_slice_out", lambda: ttnn.slice(k8, [0, i * H, 0, 0], [1, (i + 1) * H, D, S_PAD], [1, 1, 1, 1], memory_config=DRAM))
                yv = _r("v_slice_out", lambda: ttnn.slice(v8, [0, i * H, 0, 0], [1, (i + 1) * H, S_PAD, D], [1, 1, 1, 1], memory_config=DRAM))
                staged += [(yk, layer.kt), (yv, layer.vt)]
            ttnn.deallocate(k8); ttnn.deallocate(v8)
            return staged

        for i, layer in enumerate(layers):
            wkv, bkv = self._w2(i)
            f = _r("kv_linear", lambda: F.unsqueeze_to_4D_at_dim_1(lin(src, wkv, bkv)))
            k, v = _r("kv_heads", lambda: heads(f, H))
            ttnn.deallocate(f)
            if padded:
                yk = k if k.dtype == BFP8 else _r("k_typecast", lambda: ttnn.typecast(k, layer.kt.dtype, memory_config=DRAM))
                yv = _r("v_clear", lambda: vclear(v, i, lambda: self._vbias(i)))
                if yk is not k:
                    ttnn.deallocate(k)
                ttnn.deallocate(v)
            else:
                kp = _r("k_pad", lambda: ttnn.pad(k, [(0, 0), (0, 0), (0, 0), (0, pad)], 0.0, memory_config=HM))
                vp = _r("v_pad", lambda: ttnn.pad(v, [(0, 0), (0, 0), (0, pad), (0, 0)], 0.0, memory_config=HM))
                ttnn.deallocate(k); ttnn.deallocate(v)
                yk = _r("k_typecast", lambda: ttnn.typecast(kp, layer.kt.dtype, memory_config=DRAM))
                yv = _r("v_typecast", lambda: ttnn.typecast(vp, layer.vt.dtype, memory_config=DRAM))
                ttnn.deallocate(kp); ttnn.deallocate(vp)
            staged += [(yk, layer.kt), (yv, layer.vt)]
        ttnn.deallocate(src)
        return staged
