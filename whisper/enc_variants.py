"""tt-metal's Whisper encoder (transformer stack) re-stated with its numeric settings exposed as knobs.

knobs (defaults = what tt-metal ships):
  qkv_dtype   output dtype of the fused Q/K/V linear                     bfloat8_b
  qkv_cfg     compute kernel config of that linear                        None (op default)
  exp_approx  approximate exp in the attention softmax                    True
  sdpa_fid    math fidelity of the attention program                      HiFi2
  sdpa_fp32   32-bit accumulation in the attention program                False
  mm_fid      math fidelity of out_proj / fc1 / fc2                       HiFi2
  mm_fp32     32-bit accumulation in out_proj / fc1 / fc2                 False
  gelu_exact  fc1 without fused activation, then accurate GELU            False
  ln_fp32     32-bit accumulation in the layer norms                      False
  stream32    residual stream kept in float32 (out_proj / fc2 write float32) False
speed knobs (only with impl="fast"; enc_speed.py measures them):
  impl        "v1" = the op sequence above (tt-metal's, with DRAM<->L1 copies); "fast" = layer_fast();
              "shard" = layer_sharded() (residual stream block-sharded; uses pc/ibw/fp32_ops/gelu_* too)  v1
  mem         fast: where every activation lives, "l1" or "dram" (interleaved; no to_memory_config)  l1
  sq, sk      SDPA q / k chunk sizes                                                                 256, 256
  fc1_dtype   output dtype of fc1 (FFN hidden activation)                                            bfloat16
  fc1_fid     math fidelity of fc1 / fc2 (None = mm_fid)                                             None
  op_fid      math fidelity of out_proj (None = mm_fid)                                              None
  pc          matmul program configs: None = core_grid auto config, "2d" = explicit 2D multicast
  ibw         in0_block_w for pc="2d" (per matmul: dict name->int, or one int)                       8
  pc_ops      matmuls that get the pc config                                                         all four
  gelu_p      parameter of the GELU fused via the 2D program config (1.0 = fast approximate)         0.0
  qkv_fid     fast: math fidelity of the Q/K/V linear, 16-bit accumulation (None = qkv_cfg)          None
  fp32_ops    fast: matmuls with 32-bit accumulation, e.g. "out_proj/fc2" (free with pc="2d")              ""
  sdpa_mm_fid fast/shard: SDPAProgramConfig.matmul_math_fidelity (None = sdpa_fid)                   None
  sdpa_x      fast/shard: extra SDPAProgramConfig fields, "name:int/name:True"                         ""
  w8          fast/shard: weights stored bfloat8_b for these matmuls, e.g. "qkv/out_proj/fc1/fc2"     ""
  gelu_op     UnaryOpType fused into fc1 with pc="2d" ("GELU" = erf GELU as PyTorch; "GELU_TANH")     GELU
  fc1_11      shard: fc1 on a 10 x 11 grid (LN2 output copied to L1 interleaved first; fc1 output interleaved)  False
  fc1_act     shard: GELU fused into fc1 (False = no activation; timing only, wrong output)             True
  fc1k        shard: fc1 + GELU as our own program (enc_fc1.py: 32-bit accumulation, fast tanh GELU on    False
              the pack thread behind the matmul); needs "fc1" in w8. True = HiFi2, "hifi3" / "hifi4" =
              that fidelity, "acc" = HiFi2 with the FP32 tanh GELU
  ln2_gain    shard: weight and bias of the layer norm in front of fc1 scaled by this factor (1 = off).   1.0
              Experiment: HiFi2 drops the lowest mantissa bit of the activations (-0.28% on average)
  dc          shard: residual stream without its mean over the model dimension ("DC-free").                 False
              Only layer norms read the stream, and a layer norm ignores a constant added to all 1280 values of a
              frame; in the trained model that constant grows to 5 - 17 standard deviations (ln_fold_study.py),
              which costs a bfloat16 stream 3 - 4 of its 8 significand bits. With dc the writers do not produce it:
              out_proj and fc2 get weights and biases centered over their outputs (on the host, exact), and the
              embedding is centered once on the device. Same function, different rounding.
  an          shard, with dc and fc1k="swap": every "residual addition + layer norm" pair as ONE program of     False
              our own (enc_addnorm.py): h1 = h + o and x = h1 * rsqrt(mean(h1^2) + eps), 8 us instead of 21.
              No mean is computed (dc: the stream has none); gamma and beta move into the weights and the bias
              of the matmul that reads x (Q/K/V, fc1), whose weights are also centered over their inputs so that
              what is left of a frame's mean cancels. The last addition and the final layer norm stay tt-metal's.
              an="fc1": the pair in front of fc1 runs inside fc1's launch (enc_fc1.Fc1K.fused), same bits.
  r5          shard: matmuls (of w8) whose weights are rounded to 5 significant bits on the host, the bits a      ""
              single multiplier pass (LoFi) reads of in1: the pass then drops nothing of them, where it would
              otherwise cut every weight down (-1.3% on average). E.g. "fc2/out_proj" with fc1_fid=LO, op_fid=LO.
  qkvk        shard, with an: the Q/K/V linear as our own program (enc_qkv.py), which writes q, k and v straight   False
              into the layout the attention reads (no nlp_create_qkv_heads). One multiplier pass like tt-metal's,
              32-bit accumulation, weights rounded to the 5 bits that pass reads (see r5).
  cat         shard: the attention program writes its heads side by side itself (output_concat_heads) instead      False
              of nlp_concat_heads behind it.
  g7          with qkvk / fc1k="lofi": a multiplier pass reads 7 significant bits of in0; a bfloat16 x has 8, so  ""
              the pass cuts every second value by one unit of its last bit: x @ W comes out 1/384 (0.26%) too
              small, always in the same direction (gelu_probe.py r5 / r5 x7). The weights of the matmuls named
              here ("fc1/fc2"; fc2 / out_proj only when in r5; True = "qkv/fc1", the first, wrong choice) get
              the factor back (1 + 1/384, before they are rounded; the bias is not touched): no cost.
              Which ones need it: enc_block_err.py (gain of the two updates of a layer).
  sdk         with qkvk: the attention as our own program (enc_sdpa.SdpaK, kernels/esd_compute.cpp) on        False
              operands the Q/K/V program leaves resident in L1 (enc_qkv.QkvS): no pages, no row maximum, one
              multiplier pass for P @ V (V rounded to 5 bits by its producer), bfloat16 output block-sharded
              for out_proj. g7 names for it: "v" (the V weights: the 5-bit rounding takes the packer's +1/384
              away that cancels x's cut in Q and K) and "out_proj" (it reads a bfloat16 tensor now).
  fc1ns       weight slots of our fc1 program (2..4). With 2 the third and fourth group's weights can only be     2
              fetched when the first and second are computed, and arrive 3-4 us after the FPU is ready for them
              (same bits either way; 3 needs 183 KB more of L1 during fc1).
  gp          the packer rounds twice on the way from 32-bit DEST to an 8-bit tile (to 8 significant bits,    ""
              then to the block's 7, halves up): every 8-bit activation comes out 1/384 too LARGE on average
              (gelu_probe.py o8, pack8_study.py). The matmuls named here ("fc2/out_proj"; they read such an
              activation; they must be in r5) get weights divided by 1 + 1/384.
              (In the Q/K/V program the two effects meet and cancel: x cut on the way in, q / k / v packed.)
"""
import ttnn
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

STOCK = dict(qkv_dtype=ttnn.bfloat8_b, qkv_cfg=None, exp_approx=True, sdpa_fid=ttnn.MathFidelity.HiFi2, sdpa_fp32=False,
             mm_fid=ttnn.MathFidelity.HiFi2, mm_fp32=False, gelu_exact=False, ln_fp32=False, stream32=False,
             impl="v1", mem="l1", sq=256, sk=256, fc1_dtype=ttnn.bfloat16, fc1_fid=None, op_fid=None, pc=None, ibw=8,
             pc_ops=("qkv", "out_proj", "fc1", "fc2"), gelu_p=0.0, gelu_op="GELU", qkv_fid=None, fp32_ops="",
             sdpa_mm_fid=None, w8="", sdpa_x="", fc1_11=False, fc1_act=True, fc1k=False, ln2_gain=1.0, dc=False, an=False, cat=False, r5="", qkvk=False, fc1g="", g7="", gp="", sdk=False, fc1ns=2, pre=False)
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG


HOOK = None   # profiling hook (enc_speed.py): HOOK(name, fn) runs fn and returns its result; None = call fn directly


def _r(name, fn):
    return fn() if HOOK is None else HOOK(name, fn)


def kcfg(dev, fid, fp32, l1acc=True, approx=False):
    return ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=fid, math_approx_mode=approx,
                                                  fp32_dest_acc_en=fp32, packer_l1_acc=l1acc)


def _pc2d(dev, name, M, K, N, ibw, act=None, fp32=False):
    """explicit 2D multicast config for an interleaved [M, K] x [K, N] matmul (sizes in elements); rows of the grid
    take M, columns take N. Grid trimmed so that no row/column is idle."""
    g = dev.compute_with_storage_grid_size()
    Mt, Kt, Nt = -(-M // 32), K // 32, N // 32
    pm = -(-Mt // g.y)
    rows = -(-Mt // pm)
    pn = -(-Nt // g.x)
    cols = -(-Nt // pn)
    if isinstance(ibw, str):                       # "qkv:5/fc2:16"
        ibw = {kk: int(v) for kk, v in (t.split(":") for t in ibw.split("/"))}
    w = ibw.get(name, 8) if isinstance(ibw, dict) else ibw
    while Kt % w:
        w -= 1
    lim = 4 if fp32 else 8
    best = (1, 1)
    for sh in range(1, pm + 1):
        for sw in range(1, pn + 1):
            if pm % sh == 0 and pn % sw == 0 and sh * sw <= lim and (sh * sw, sw) > (best[0] * best[1], best[1]):
                best = (sh, sw)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cols, rows), in0_block_w=w, out_subblock_h=best[0],
        out_subblock_w=best[1], per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=act, fuse_batch=True)


def make_layer(knobs=None):
    """Returns layer(config, hidden_states, parameters_of_that_layer) for the given knobs."""
    k = dict(STOCK)
    k.update(knobs or {})
    if k["impl"] == "fast":
        return layer_fast(k)
    if k["impl"] == "shard":
        return layer_sharded(k)

    def layer(config, h, p):
        dev = h.device()
        g = dev.compute_with_storage_grid_size()
        cg = ttnn.CoreGrid(y=g.y, x=g.x)
        mm = kcfg(dev, k["mm_fid"], k["mm_fp32"])
        ln = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=k["ln_fp32"])
        heads = config.encoder_attention_heads
        sdt = ttnn.float32 if k["stream32"] else ttnn.bfloat16
        h = F.unsqueeze_to_4D_at_dim_1(h)
        # ---- self-attention
        res = h
        x = _r("ln1", lambda: ttnn.layer_norm(h, weight=p.self_attn_layer_norm.weight, bias=p.self_attn_layer_norm.bias,
                                              memory_config=DRAM, compute_kernel_config=ln))
        if x.dtype != ttnn.bfloat16:
            x = _r("ln1_typecast", lambda: ttnn.typecast(x, ttnn.bfloat16))
        kw = dict(bias=p.self_attn.query_key_value.bias, core_grid=cg, memory_config=L1, dtype=k["qkv_dtype"])
        if k["qkv_cfg"] is not None:
            kw["compute_kernel_config"] = kcfg(dev, *k["qkv_cfg"])
        qkv = _r("qkv_linear", lambda: ttnn.linear(x, _w(p.self_attn.query_key_value.weight, "qkv", k), **kw))
        ttnn.deallocate(x)
        qkv = F.unsqueeze_to_4D_at_dim_1(_r("qkv_to_dram", lambda: ttnn.to_memory_config(qkv, DRAM)))
        q, kk, v = _r("create_heads", lambda: ttnn.experimental.nlp_create_qkv_heads(
            qkv, num_heads=heads, num_kv_heads=heads, transpose_k_heads=False, memory_config=DRAM))
        ttnn.deallocate(qkv)
        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(g.x, g.y), q_chunk_size=256, k_chunk_size=256,
                                    exp_approx_mode=k["exp_approx"])
        a = _r("sdpa", lambda: ttnn.transformer.scaled_dot_product_attention(
            q, kk, v, scale=(config.d_model // heads) ** -0.5, attn_mask=None, is_causal=False, program_config=pc,
            compute_kernel_config=kcfg(dev, k["sdpa_fid"], k["sdpa_fp32"], approx=k["exp_approx"]), memory_config=DRAM))
        for t in (q, kk, v):
            ttnn.deallocate(t)
        a = _r("concat_heads", lambda: ttnn.experimental.nlp_concat_heads(a))
        a = _r("attn_to_l1", lambda: ttnn.to_memory_config(a, L1))
        a = _r("out_proj", lambda: ttnn.linear(a, p.self_attn.out_proj.weight, bias=p.self_attn.out_proj.bias, core_grid=cg,
                                               memory_config=L1, compute_kernel_config=mm, dtype=sdt))
        a = _r("out_proj_to_dram", lambda: ttnn.to_memory_config(a, DRAM))
        h = _r("add1", lambda: res + a)
        # ---- feed-forward
        res = h
        x = _r("ln2", lambda: ttnn.layer_norm(h, weight=p.final_layer_norm.weight, bias=p.final_layer_norm.bias,
                                              memory_config=DRAM, compute_kernel_config=ln))
        if x.dtype != ttnn.bfloat16:
            x = _r("ln2_typecast", lambda: ttnn.typecast(x, ttnn.bfloat16))
        x = _r("ln2_to_l1", lambda: ttnn.to_memory_config(x, L1))
        if k["gelu_exact"]:
            x = _r("fc1", lambda: ttnn.linear(x, _w(p.fc1.weight, "fc1", k), bias=p.fc1.bias, core_grid=cg, memory_config=L1,
                                              compute_kernel_config=mm))
            x = _r("gelu", lambda: ttnn.gelu(x, fast_and_approximate_mode=False, memory_config=L1))
        else:
            x = _r("fc1", lambda: ttnn.linear(x, _w(p.fc1.weight, "fc1", k), bias=p.fc1.bias, activation="gelu", core_grid=cg,
                                              memory_config=L1, compute_kernel_config=mm))
        x = _r("fc2", lambda: ttnn.linear(x, _w(p.fc2.weight, "fc2", k), bias=p.fc2.bias, core_grid=cg, memory_config=L1,
                                          compute_kernel_config=mm, dtype=sdt))
        x = _r("fc2_to_dram", lambda: ttnn.to_memory_config(x, DRAM))
        return _r("add2", lambda: res + x)

    return layer


def layer_fast(k):
    """Same math as the v1 layer; activations stay in one memory (k["mem"]) so there are no to_memory_config copies;
    optional explicit matmul program configs, SDPA chunk sizes, cheaper formats (see knobs)."""
    assert not k["stream32"] and not k["gelu_exact"]
    M = L1 if k["mem"] == "l1" else DRAM
    cache = {}

    def layer(config, h, p):
        dev = h.device()
        if "cg" not in cache:
            g = dev.compute_with_storage_grid_size()
            cache["g"] = g
            cache["cg"] = ttnn.CoreGrid(y=g.y, x=g.x)
            cache["ln"] = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                                 fp32_dest_acc_en=k["ln_fp32"])
            cache["fc1"] = kcfg(dev, k["fc1_fid"] or k["mm_fid"], k["mm_fp32"] or "fc1" in k["fp32_ops"])
            cache["fc2"] = kcfg(dev, k["fc1_fid"] or k["mm_fid"], k["mm_fp32"] or "fc2" in k["fp32_ops"])
            cache["op"] = kcfg(dev, k["op_fid"] or k["mm_fid"], k["mm_fp32"] or "out_proj" in k["fp32_ops"])
            cache["qkv"] = kcfg(dev, *k["qkv_cfg"]) if k["qkv_cfg"] is not None else None
            if k["qkv_fid"] is not None:
                cache["qkv"] = kcfg(dev, k["qkv_fid"], "qkv" in k["fp32_ops"])
            cache["sdpa"] = kcfg(dev, k["sdpa_fid"], k["sdpa_fp32"], approx=k["exp_approx"])
            cache["sdpa_pc"] = _sdpa_pc(g, k)
        g, cg, ln = cache["g"], cache["cg"], cache["ln"]
        heads, d = config.encoder_attention_heads, config.d_model
        S = h.shape[-2]

        def mmkw(name, N, Kd, cfg, act=None):
            kw = dict(memory_config=M)
            if cfg is not None:
                kw["compute_kernel_config"] = cfg
            if k["pc"] == "2d" and name in k["pc_ops"]:
                key = (name, S)
                if key not in cache:
                    ga = None
                    if act:
                        op = getattr(ttnn.UnaryOpType, k["gelu_op"])
                        ga = ttnn.UnaryWithParam(op) if k["gelu_p"] is None else ttnn.UnaryWithParam(op, k["gelu_p"])
                    cache[key] = _pc2d(dev, name, S, Kd, N, k["ibw"], act=ga, fp32=k["mm_fp32"] or name in k["fp32_ops"])
                kw["program_config"] = cache[key]
            else:
                kw["core_grid"] = cg
                if act:
                    kw["activation"] = act
            return kw

        h = F.unsqueeze_to_4D_at_dim_1(h)
        x = _r("ln1", lambda: ttnn.layer_norm(h, weight=p.self_attn_layer_norm.weight, bias=p.self_attn_layer_norm.bias,
                                              memory_config=M, compute_kernel_config=ln))
        qkv = _r("qkv_linear", lambda: ttnn.linear(x, _w(p.self_attn.query_key_value.weight, "qkv", k), bias=p.self_attn.query_key_value.bias,
                                                   dtype=k["qkv_dtype"], **mmkw("qkv", 3 * d, d, cache["qkv"])))
        ttnn.deallocate(x)
        q, kk, v = _r("create_heads", lambda: ttnn.experimental.nlp_create_qkv_heads(
            qkv, num_heads=heads, num_kv_heads=heads, transpose_k_heads=False, memory_config=M))
        ttnn.deallocate(qkv)
        a = _r("sdpa", lambda: ttnn.transformer.scaled_dot_product_attention(
            q, kk, v, scale=(d // heads) ** -0.5, attn_mask=None, is_causal=False, program_config=cache["sdpa_pc"],
            compute_kernel_config=cache["sdpa"], memory_config=M))
        for t in (q, kk, v):
            ttnn.deallocate(t)
        a2 = _r("concat_heads", lambda: ttnn.experimental.nlp_concat_heads(a, memory_config=M))
        ttnn.deallocate(a)
        o = _r("out_proj", lambda: ttnn.linear(a2, _w(p.self_attn.out_proj.weight, "out_proj", k), bias=p.self_attn.out_proj.bias,
                                               dtype=ttnn.bfloat16, **mmkw("out_proj", d, d, cache["op"])))
        ttnn.deallocate(a2)
        h1 = _r("add1", lambda: ttnn.add(h, o, memory_config=M))
        ttnn.deallocate(o)
        x = _r("ln2", lambda: ttnn.layer_norm(h1, weight=p.final_layer_norm.weight, bias=p.final_layer_norm.bias,
                                              memory_config=M, compute_kernel_config=ln))
        y = _r("fc1", lambda: ttnn.linear(x, _w(p.fc1.weight, "fc1", k), bias=p.fc1.bias, dtype=k["fc1_dtype"],
                                          **mmkw("fc1", 4 * d, d, cache["fc1"], act="gelu")))
        ttnn.deallocate(x)
        z = _r("fc2", lambda: ttnn.linear(y, _w(p.fc2.weight, "fc2", k), bias=p.fc2.bias, dtype=ttnn.bfloat16,
                                          **mmkw("fc2", d, 4 * d, cache["fc2"])))
        ttnn.deallocate(y)
        out = _r("add2", lambda: ttnn.add(h1, z, memory_config=M))
        ttnn.deallocate(z); ttnn.deallocate(h1)
        return out

    return layer


def _sub(pm, pn, fp32):
    lim, best = (4 if fp32 else 8), (1, 1)
    for sh in range(1, pm + 1):
        for sw in range(1, pn + 1):
            if pm % sh == 0 and pn % sw == 0 and sh * sw <= lim and (sh * sw, sw) > (best[0] * best[1], best[1]):
                best = (sh, sw)
    return best


def _sdpa_pc(g, k):
    kw = dict(compute_with_storage_grid_size=(g.x, g.y), q_chunk_size=k["sq"], k_chunk_size=k["sk"],
              exp_approx_mode=k["exp_approx"])
    if k["sdpa_mm_fid"] is not None:
        kw["matmul_math_fidelity"] = k["sdpa_mm_fid"]
    for t in filter(None, k["sdpa_x"].split("/")):          # e.g. "k_splits:2/max_cores_per_head_batch:8"
        kk, v = t.split(":")
        kw[kk] = {"True": True, "False": False}.get(v, None) if v in ("True", "False") else int(v)
    return ttnn.SDPAProgramConfig(**kw)


_W8 = {}


def _w(t, name, k):
    """weight t, or its bfloat8_b copy (made once per tensor) when name is listed in k["w8"]"""
    if name not in k["w8"]:
        return t
    gp = name in k["gp"].split("/")
    assert not gp or name in k["r5"], "gp needs r5"
    gf = G7 if (_g7(k, name) and name in k["r5"]) else (1.0 / G7 if gp else 1.0)   # g7 / gp: see the knob list
    key = (id(t), name in k["r5"], gf)
    if key not in _W8:
        if key[1]:                                           # the nearest value with 5 significant bits
            import enc_qkv
            w5 = enc_qkv.round_bits(ttnn.to_torch(t).double() * gf, 5).float()
            t8 = ttnn.from_torch(w5, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=t.device(), memory_config=DRAM)
        else:
            t8 = ttnn.typecast(t, ttnn.bfloat8_b)
        _W8[key] = (t, t8)                                   # keep t referenced so id() stays unique
    return _W8[key][1]


_DC = {}         # id(weight): (weight, centered weight, centered bias)


def _dc(w, b, k):
    """dc: (weight [.., in, out], bias) of a writer of the residual stream with the mean over `out` removed, so
    that its output has no mean over the model dimension (made once per tensor, on the host)."""
    if not k["dc"]:
        return w, b
    key = id(w)
    if key not in _DC:
        mk = lambda t, like: ttnn.from_torch(t, dtype=like.dtype, layout=like.layout, device=like.device(), memory_config=DRAM)
        wt, bt = ttnn.to_torch(w).float(), ttnn.to_torch(b).float()
        _DC[key] = (w, mk(wt - wt.mean(-1, keepdim=True), w), mk(bt - bt.mean(-1, keepdim=True), b))
    return _DC[key][1:]


_AN = {}         # "k": enc_addnorm.AddNorm; ("qkv", id(weight)): (weight, folded weight, folded bias)


def _an_obj(dev, S, d):
    if "k" not in _AN:
        import enc_addnorm
        _AN["k"] = enc_addnorm.AddNorm(dev, S, d)
    return _AN["k"]


def _fold(w, b, g, be):
    """an: LN(h) @ W + b for a norm that only scales, x = h * rsqrt(mean(h^2) + eps), and a stream without a mean:
    x @ W' + b' with W' = gamma W centered over the inputs, b' = beta @ W + b. w: torch [in, out]."""
    w, b, g, be = (t.double() for t in (w, b, g, be))
    gw = g[:, None] * w
    return (gw - gw.mean(0, keepdim=True)).float(), (be @ w + b).float()


def _ln_host(ln, d):
    return (ttnn.to_torch(t).float().reshape(-1)[:d] for t in (ln.weight, ln.bias))


def _an_qkv(p, d):
    """(weight, bias) of the Q/K/V matmul with the layer norm in front of it folded in (once per layer)"""
    wt, bt = p.self_attn.query_key_value.weight, p.self_attn.query_key_value.bias
    key = ("qkv", id(wt))
    if key not in _AN:
        w = ttnn.to_torch(wt).float().reshape(d, -1)
        w2, b2 = _fold(w, ttnn.to_torch(bt).float().reshape(-1)[:w.shape[1]], *_ln_host(p.self_attn_layer_norm, d))
        mk = lambda t, like: ttnn.from_torch(t.reshape(list(like.shape)), dtype=like.dtype, layout=like.layout, device=like.device(),
                                             memory_config=DRAM)
        _AN[key] = (wt, mk(w2, wt), mk(b2, bt))
    return _AN[key][1:]


_QKVK = {}       # "k": enc_qkv.QkvK; id(weight): (weight, laid-out weights + bias in DRAM)


def _qkvk_obj(dev, S, d, heads, sd=False):
    import enc_qkv
    if "k" not in _QKVK:
        _QKVK["k"] = enc_qkv.QkvK(dev, S, d, heads)
    if sd and "ks" not in _QKVK:
        _QKVK["ks"] = enc_qkv.QkvS(dev, S, d, heads)
        _QKVK["k"].begin()
        _QKVK["ks"].tg = _QKVK["k"].tg             # (one state tensor for both)
    return _QKVK["ks" if sd else "k"]


def _sdpa_obj(dev, S, d, heads):
    if "sd" not in _QKVK:
        import enc_sdpa
        _QKVK["sd"] = enc_sdpa.SdpaK(dev, S, d, heads)
    return _QKVK["sd"]


def _qkvk(dev, S, d, heads, p, k):
    """(the program object, this layer's weights laid out for it: the layer norm in front folded in, rounded to the 5
    significant bits a single multiplier pass reads); the layout happens once per layer, eagerly"""
    sd = bool(k["sdk"])
    K = _qkvk_obj(dev, S, d, heads, sd)
    _qkvk_obj(dev, S, d, heads).begin()          # no-op inside encoder(); for a layer called on its own (profiling)
    if sd:
        K.tg = _QKVK["k"].tg
    wt, bt = p.self_attn.query_key_value.weight, p.self_attn.query_key_value.bias
    g7, g7v = _g7(k, "qkv"), sd and _g7(k, "v")
    key = (id(wt), g7, sd, g7v)
    if key not in _QKVK:
        import enc_qkv
        w = ttnn.to_torch(wt).double().reshape(d, -1)
        w, b = _fold(w.float(), ttnn.to_torch(bt).float().reshape(-1)[:w.shape[1]], *_ln_host(p.self_attn_layer_norm, d))
        w, b = w.double() * (G7 if g7 else 1.0), b.double()
        if sd:                                   # the attention's scale in q; v's lost 1/384
            sc = (d // heads) ** -0.5
            w[:, :d] *= sc
            b[:d] *= sc
            if g7v:
                w[:, 2 * d:] *= G7
        _QKVK[key] = (wt, K.pack(enc_qkv.round_bits(w, 5).float(), b.float()))
    return K, _QKVK[key][1]


G7 = 1.0 + 1.0 / 384    # what a multiplier pass loses of a bfloat16 in0 (knob g7), and what the 8-bit packer adds (gp)


def _g7(k, name):
    g = k["g7"]
    return name in ("qkv/fc1" if g is True else (g or "")).split("/")


_FC1K = {}       # "k": enc_fc1.Fc1K; id(weight): (weight, laid-out weights + bias in DRAM)
ACTIVE = {}      # knobs of the installed variant
_PRE = {}        # "p": enc_fc1.Pre (knob pre)


def _pre_obj(dev):
    """knob pre: the weight slot that outlives the programs (enc_fc1.Pre): fc1's first weight group is fetched during
    the attention program, the next layer's Q/K/V's during fc1 - both programs start with their x alone on the NoC."""
    if "p" not in _PRE:
        import enc_fc1
        _PRE["p"] = enc_fc1.Pre(dev)
    return _PRE["p"]


def _fc1k_obj(dev, S, d, k):
    """fc1k=True: fast tanh GELU, HiFi2. "acc": the FP32 tanh form instead. "hifi3" / "hifi4": that fidelity.
    "swap": HiFi2 with the operands on the other sides (the 8-bit weights where the multiplier reads 7 bits: exact).
    "lofi": ONE multiplier pass, x @ W, the weights rounded to the 5 bits that pass reads (r5).
    fc1g: our own GELU routine (one SFPU call per sub-block, half the SFPU time of tt-metal's fast tanh form):
    "p8" kernels/gelu_p8.h (relu - a q(a)^8, max error 1.6e-6), "r7" kernels/gelu_r7i.h (degree-7 bump, 1.7e-4)."""
    key = ("k", str(k["fc1k"]), k["fc1g"], k["fc1ns"])
    if key not in _FC1K:
        import enc_fc1
        _FC1K[key] = enc_fc1.Fc1K(dev, S, d, fast_gelu=k["fc1k"] != "acc", r7=k["fc1g"], ns=k["fc1ns"],
                                  fid={"hifi3": ttnn.MathFidelity.HiFi3, "hifi4": HF4, "lofi": LO}.get(k["fc1k"], HF2),
                                  swap=k["fc1k"] == "swap")
    return _FC1K[key]


def _fc1k(dev, S, d, p, k):
    """(the program object, this layer's weights laid out for it); the layout happens once per layer, eagerly"""
    K = _fc1k_obj(dev, S, d, k)
    K.begin()                                    # no-op inside encoder(); for a layer called on its own (profiling)
    key = (id(p.fc1.weight), K.swap, bool(k["an"]), K.nb, _g7(k, "fc1"))    # the layouts differ; an: the layer norm folded in
    if key not in _FC1K:
        assert "fc1" in k["w8"], "fc1k needs 8-bit fc1 weights"
        if K.swap:                               # rounded to 8 bits on the host, in the transposed orientation
            w, b = ttnn.to_torch(p.fc1.weight).float().reshape(-1, 4 * d), ttnn.to_torch(p.fc1.bias).float().reshape(-1)[:4 * d]
            if k["an"]:
                w, b = _fold(w, b, *_ln_host(p.final_layer_norm, d))
            wg = K.pack_swap(w, b)
        elif K.nb > 1:                           # one pass: rounded on the host to the 5 significant bits it reads
            import enc_qkv
            w, b = ttnn.to_torch(p.fc1.weight).float().reshape(-1, 4 * d), ttnn.to_torch(p.fc1.bias).float().reshape(-1)[:4 * d]
            if k["an"]:
                w, b = _fold(w, b, *_ln_host(p.final_layer_norm, d))
            w8 = ttnn.from_torch(enc_qkv.round_bits(w * (G7 if _g7(k, "fc1") else 1.0), 5).float().reshape(1, 1, d, 4 * d), dtype=ttnn.bfloat8_b,
                                 layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)
            wg = K.pack(w8, b)
            ttnn.deallocate(w8)
        else:
            wg = K.pack(_w(p.fc1.weight, "fc1", k), ttnn.to_torch(p.fc1.bias))
        _FC1K[key] = (p.fc1.weight, wg)
    return K, _FC1K[key][1]


class ShardPlan:
    """Residual stream block-sharded over a rows x 10 grid: shard = pm tiles of rows x 4 tiles of columns (the last row of
    cores holds a partial shard when 1500 frames = 47 tiles are not a multiple of pm). The FFN hidden activation uses
    the same grid with 16-tile-wide shards."""

    def __init__(self, dev, S, D, k):
        g = dev.compute_with_storage_grid_size()
        self.cols = 10
        Mt = -(-S // 32)
        self.pm = -(-Mt // g.y)
        self.rows = -(-Mt // self.pm)
        Dt = D // 32
        self.bw = Dt // self.cols                 # 4 tiles
        grid = ttnn.CoreGrid(y=self.rows, x=self.cols)
        mk = lambda w: ttnn.create_sharded_memory_config((self.pm * 32, w * 32), core_grid=grid,
                                                         strategy=ttnn.ShardStrategy.BLOCK,
                                                         orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                                         use_height_and_width_as_shard_shape=True)
        self.mc = mk(self.bw)
        self.mc_ffn = mk(4 * self.bw)
        self.ln_pc = ttnn.LayerNormShardedMultiCoreProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(self.cols, self.rows), subblock_w=min(self.bw, 4),
            block_h=self.pm, block_w=self.bw, inplace=False)
        cc = ttnn.CoreCoord(self.cols, self.rows)
        fp = lambda n: k["mm_fp32"] or n in k["fp32_ops"]
        op = getattr(ttnn.UnaryOpType, k["gelu_op"])
        gelu = ttnn.UnaryWithParam(op) if k["gelu_p"] is None else ttnn.UnaryWithParam(op, k["gelu_p"])
        ibw = k["ibw"]
        if isinstance(ibw, str):
            ibw = {kk: int(v) for kk, v in (t.split(":") for t in ibw.split("/"))}
        if not isinstance(ibw, dict):
            ibw = {}

        def mm(name, Kt, Nt, w, act=None):
            pn = Nt // self.cols
            sh, sw = _sub(self.pm, pn, fp(name))
            return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=cc, in0_block_w=ibw.get(name, w), out_subblock_h=sh, out_subblock_w=sw,
                per_core_M=self.pm, per_core_N=pn, transpose_mcast=False, fused_activation=act, fuse_batch=True)
        self.qkv = mm("qkv", Dt, 3 * Dt, self.bw)          # in0 sharded: in0_block_w must divide the shard width
        self.out_proj = mm("out_proj", Dt, Dt, 8)          # in0 interleaved (from concat_heads)
        self.out_proj_s = mm("out_proj", Dt, Dt, self.bw)  # in0 block-sharded (sdk)
        self.fc1 = mm("fc1", Dt, 4 * Dt, self.bw, gelu)
        self.fc2 = mm("fc2", 4 * Dt, Dt, 4 * self.bw)
        if not k["fc1_act"]:
            self.fc1 = mm("fc1", Dt, 4 * Dt, self.bw, None)
        if k["fc1_11"]:                                    # interleaved in0 on 10 rows x 11 columns
            self.fc1_11 = _pc2d(dev, "fc1", S, D, 4 * D, {"fc1": ibw.get("fc1", self.bw)},
                                act=gelu if k["fc1_act"] else None, fp32=fp("fc1"))


def layer_sharded(k):
    """impl="shard": residual stream, layer norms, adds and the FFN block-sharded in L1 (ShardPlan); Q/K/V output and
    the attention path L1 interleaved (head split/concat and SDPA need interleaved tensors)."""
    assert not k["stream32"] and not k["gelu_exact"]
    cache = {}

    def layer(config, h, p, x=None, nxt=False, free_h=False, pn=None):
        """an: x = the normalized stream when the caller has it already (from the previous layer's program);
        nxt: return (out, x for the next layer) instead of out; pn: the next layer's parameters (knob pre)."""
        dev = h.device()
        heads, d = config.encoder_attention_heads, config.d_model
        S = h.shape[-2]
        if "ln" not in cache:
            g = dev.compute_with_storage_grid_size()
            cache["ln"] = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                                 fp32_dest_acc_en=k["ln_fp32"])
            cache["fc1"] = kcfg(dev, k["fc1_fid"] or k["mm_fid"], k["mm_fp32"] or "fc1" in k["fp32_ops"])
            cache["fc2"] = kcfg(dev, k["fc1_fid"] or k["mm_fid"], k["mm_fp32"] or "fc2" in k["fp32_ops"])
            cache["op"] = kcfg(dev, k["op_fid"] or k["mm_fid"], k["mm_fp32"] or "out_proj" in k["fp32_ops"])
            cache["qkv"] = kcfg(dev, k["qkv_fid"] or LO, "qkv" in k["fp32_ops"])
            cache["sdpa"] = kcfg(dev, k["sdpa_fid"], k["sdpa_fp32"], approx=k["exp_approx"])
            cache["sdpa_pc"] = _sdpa_pc(g, k)
        if S not in cache:
            cache[S] = ShardPlan(dev, S, d, k)
        P, ln = cache[S], cache["ln"]
        h = F.unsqueeze_to_4D_at_dim_1(h)
        if not h.is_sharded():                      # only when called on an interleaved tensor (profiling)
            h = ttnn.to_memory_config(h, P.mc)
        A = None
        if k["an"]:
            assert k["dc"] and k["fc1k"] in ("swap", "lofi") and k["ln2_gain"] == 1.0, "an needs dc=1 and fc1k=swap or lofi"
            A = _an_obj(dev, S, d)
            A.begin()                               # no-op inside encoder(); for a layer called on its own (profiling)
            if x is None:
                x = _r("ln1", lambda: A(h))
            if not k["qkvk"]:
                wq, bq = _an_qkv(p, d)
        else:
            x = _r("ln1", lambda: ttnn.layer_norm(h, weight=p.self_attn_layer_norm.weight, bias=p.self_attn_layer_norm.bias,
                                                  memory_config=P.mc, program_config=P.ln_pc, compute_kernel_config=ln))
            wq, bq = p.self_attn.query_key_value.weight, p.self_attn.query_key_value.bias
        a2 = None
        if k["qkvk"]:
            assert A is not None, "qkvk needs an"
            Kq, wgq = _qkvk(dev, S, d, heads, p, k)
            PRE, pf = None, None
            if k["pre"]:
                assert k["sdk"] and k["an"] == "fc1", "pre needs sdk and an=fc1"
                import enc_fc1
                PRE = _pre_obj(dev)
                PRE.begin()                         # no-op inside encoder(); for a layer called on its own (profiling)
                Kf, wgf = _fc1k(dev, S, d, p, k)    # fc1's first group: fetched by the attention program
                pf = (PRE, wgf, Kf.tg.buffer_address(), enc_fc1.T_W, enc_fc1.T_ONE)
            q, kk, v = _r("qkv", lambda: Kq(x, wgq, pre=PRE) if PRE is not None else Kq(x, wgq))
            ttnn.deallocate(x)
            if k["sdk"]:                            # (kk, v: the column's K and V arenas)
                a2 = _r("sdpa", lambda: _sdpa_obj(dev, S, d, heads)(q, kk, v, P.mc, pf=pf))
                for t in (q, kk, v):
                    ttnn.deallocate(t)
        else:
            qkv = _r("qkv_linear", lambda: ttnn.linear(x, _w(wq, "qkv", k), bias=bq,
                                                       dtype=k["qkv_dtype"], memory_config=L1, program_config=P.qkv,
                                                       compute_kernel_config=cache["qkv"]))
            ttnn.deallocate(x)
            q, kk, v = _r("create_heads", lambda: ttnn.experimental.nlp_create_qkv_heads(
                qkv, num_heads=heads, num_kv_heads=heads, transpose_k_heads=False, memory_config=L1))
            ttnn.deallocate(qkv)
        if a2 is None:
            a = _r("sdpa", lambda: ttnn.transformer.scaled_dot_product_attention(
                q, kk, v, scale=(d // heads) ** -0.5, attn_mask=None, is_causal=False, program_config=cache["sdpa_pc"],
                compute_kernel_config=cache["sdpa"], memory_config=L1, **({"output_concat_heads": True} if k["cat"] else {})))
            for t in (q, kk, v):
                ttnn.deallocate(t)
            if k["cat"]:
                a2 = a
            else:
                a2 = _r("concat_heads", lambda: ttnn.experimental.nlp_concat_heads(a, memory_config=L1))
                ttnn.deallocate(a)
        wo, bo = _dc(p.self_attn.out_proj.weight, p.self_attn.out_proj.bias, k)
        o = _r("out_proj", lambda: ttnn.linear(a2, _w(wo, "out_proj", k), bias=bo,
                                               dtype=ttnn.bfloat16, memory_config=P.mc,
                                               program_config=P.out_proj_s if k["sdk"] else P.out_proj,
                                               compute_kernel_config=cache["op"]))
        # sdk: the Q/K/V program needs all of L1 below the stream in few pieces (34 KB to spare). The allocator hands
        # out the highest free block, so what is freed here decides where the next tensors go: a2, o and (free_h) h
        # stay until fc2's output exists; h1 and that output then lie below them, and the layer's two results (the
        # stream and the next norm) get the two blocks at the top, where h and x were when the layer began.
        hold = [a2] if k["sdk"] else []
        if not hold:
            ttnn.deallocate(a2)
        x = None
        if A is not None and k["an"] == "fc1":      # ... and fc1 in the same launch; x never becomes a tensor
            o = F.unsqueeze_to_4D_at_dim_1(o)
            K, wg = _fc1k(dev, S, d, p, k)
            fkw = {}
            if k["pre"]:                            # ... and the next layer's first Q/K/V group behind fc1's own weights
                import enc_qkv
                fkw["pre"] = _pre_obj(dev)
                if pn is not None:
                    Kn, wgn = _qkvk(dev, S, d, heads, pn, k)
                    fkw["nxt"] = (wgn, Kn.tg.buffer_address(), enc_qkv.T_W)
            h1, y = _r("add1_ln2_fc1", lambda: K.fused(h, o, wg, A, **fkw))
            if hold:
                hold.append(o)
            else:
                ttnn.deallocate(o)
        elif A is not None:
            o = F.unsqueeze_to_4D_at_dim_1(o)
            h1, x = _r("add1_ln2", lambda: A(h, o))
            ttnn.deallocate(o)
        else:
            h1 = _r("add1", lambda: ttnn.add(h, o, memory_config=P.mc))
            ttnn.deallocate(o)
            g2, b2 = p.final_layer_norm.weight, p.final_layer_norm.bias
            if k["ln2_gain"] != 1.0:
                key = ("ln2", id(g2))
                if key not in _FC1K:
                    sc = lambda t: ttnn.from_torch(ttnn.to_torch(t).float() * k["ln2_gain"], dtype=t.dtype, layout=t.layout, device=dev,
                                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    _FC1K[key] = (g2, sc(g2), sc(b2))
                _, g2, b2 = _FC1K[key]
            x = _r("ln2", lambda: ttnn.layer_norm(h1, weight=g2, bias=b2,
                                                  memory_config=P.mc, program_config=P.ln_pc, compute_kernel_config=ln))
        if x is None:
            pass
        elif k["fc1k"]:
            K, wg = _fc1k(dev, S, d, p, k)
            y = _r("fc1", lambda: K(x, wg))
        elif k["fc1_11"]:
            xi = _r("ln2_to_interleaved", lambda: ttnn.sharded_to_interleaved(x, L1))
            ttnn.deallocate(x)
            x = xi
            y = _r("fc1", lambda: ttnn.linear(x, _w(p.fc1.weight, "fc1", k), bias=p.fc1.bias, dtype=k["fc1_dtype"], memory_config=L1,
                                              program_config=P.fc1_11, compute_kernel_config=cache["fc1"]))
        else:
            y = _r("fc1", lambda: ttnn.linear(x, _w(p.fc1.weight, "fc1", k), bias=p.fc1.bias, dtype=k["fc1_dtype"], memory_config=P.mc_ffn,
                                              program_config=P.fc1, compute_kernel_config=cache["fc1"]))
        if x is not None:
            ttnn.deallocate(x)
        w2, bz = _dc(p.fc2.weight, p.fc2.bias, k)
        z = _r("fc2", lambda: ttnn.linear(y, _w(w2, "fc2", k), bias=bz, dtype=ttnn.bfloat16, memory_config=P.mc,
                                          program_config=P.fc2, compute_kernel_config=cache["fc2"]))
        ttnn.deallocate(y)
        for t in hold + ([h] if free_h else []):
            ttnn.deallocate(t)
        if A is not None and nxt:                   # the addition and the next layer's norm in one program
            z = F.unsqueeze_to_4D_at_dim_1(z)
            out, xn = _r("add2_ln1", lambda: A(h1, z))
            ttnn.deallocate(z); ttnn.deallocate(h1)
            return out, xn
        out = _r("add2", lambda: ttnn.add(h1, z, memory_config=P.mc))
        ttnn.deallocate(z); ttnn.deallocate(h1)
        return out

    layer.cache = cache
    return layer


def make_encoder(knobs=None, taps=None):
    """Returns encoder(config, inputs_embeds, *, parameters) with the same signature as tt-metal's.
    taps: optional list; every layer's output is appended to it as a torch tensor (slow, for diagnostics)."""
    k = dict(STOCK)
    k.update(knobs or {})
    layer = make_layer(knobs)

    fast = k["impl"] in ("fast", "shard")
    shard = k["impl"] == "shard"

    def encoder(config, inputs_embeds, *, parameters):
        if shard:
            S = inputs_embeds.shape[-2]
            if S not in layer.cache:
                layer.cache[S] = ShardPlan(inputs_embeds.device(), S, config.d_model, k)
            P = layer.cache[S]
            if k["pre"]:
                _pre_obj(inputs_embeds.device()).begin()
            if k["fc1k"]:                         # the fc1 program's state tensor: first in L1, gone at the end
                _fc1k_obj(inputs_embeds.device(), S, config.d_model, k).begin()
            if k["an"]:
                _an_obj(inputs_embeds.device(), S, config.d_model).begin()
            if k["qkvk"]:
                _qkvk_obj(inputs_embeds.device(), S, config.d_model, config.encoder_attention_heads).begin()
            h0 = ttnn.add(inputs_embeds, parameters.embed_positions.weight, memory_config=L1)
            if k["dc"]:                           # the embedding's mean over the model dimension, removed once
                mu = ttnn.mean(h0, dim=-1, keepdim=True, memory_config=L1)
                hc = ttnn.subtract(h0, mu, memory_config=L1)
                ttnn.deallocate(mu); ttnn.deallocate(h0)
                h0 = hc
            h = ttnn.to_memory_config(h0, P.mc)
            ttnn.deallocate(h0)
        elif fast:
            h = ttnn.add(inputs_embeds, parameters.embed_positions.weight, memory_config=L1 if k["mem"] == "l1" else DRAM)
        else:
            h = inputs_embeds + parameters.embed_positions.weight
        if k["stream32"]:
            h = ttnn.typecast(h, ttnn.float32)
        x, n_l = None, len(parameters.layers)
        for i, p in enumerate(parameters.layers):
            if shard and k["an"]:                 # the norm in front of a layer comes with the addition before it
                if i == 0:
                    h = F.unsqueeze_to_4D_at_dim_1(h)
                    x = _an_obj(h.device(), S, config.d_model)(h)
                fh = bool(k["sdk"]) and k["an"] == "fc1"
                if i + 1 < n_l:
                    h2, x = layer(config, h, p, x=x, nxt=True, free_h=fh, pn=parameters.layers[i + 1])
                else:
                    h2 = layer(config, h, p, x=x, free_h=fh)
            else:
                fh = False
                h2 = layer(config, h, p)
            if fast and not fh:
                ttnn.deallocate(h)
            h = h2
            if taps is not None:
                taps.append(ttnn.to_torch(h).float().reshape(-1, config.d_model))
        lncfg = ttnn.init_device_compute_kernel_config(h.device().arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                       fp32_dest_acc_en=k["ln_fp32"])
        if shard:
            if k["fc1k"]:
                _fc1k_obj(h.device(), S, config.d_model, k).end()
            if k["an"]:
                _an_obj(h.device(), S, config.d_model).end()
            if k["qkvk"]:
                _qkvk_obj(h.device(), S, config.d_model, config.encoder_attention_heads).end()
            if k["pre"]:
                _pre_obj(h.device()).end()
            y0 = ttnn.layer_norm(h, weight=parameters.layer_norm.weight, bias=parameters.layer_norm.bias, memory_config=P.mc,
                                 program_config=P.ln_pc, compute_kernel_config=lncfg)
            ttnn.deallocate(h)
            y = ttnn.to_memory_config(y0, DRAM)
            ttnn.deallocate(y0)
        else:
            y = ttnn.layer_norm(h, weight=parameters.layer_norm.weight, bias=parameters.layer_norm.bias, memory_config=DRAM,
                                compute_kernel_config=lncfg)
        return ttnn.typecast(y, ttnn.bfloat16) if y.dtype != ttnn.bfloat16 else y

    return encoder


def put_embedding(e, tin):
    """The front end's output e -> the encoder trace's input tin, with ZERO in the rows that pad 1500 frames to whole
    tiles. Run eagerly, the front end leaves whatever its buffers held there; tt-metal's attention op lets huge or
    non-finite padding rows of K into every real row of its result (sdpa_pad_test.py), and the encoder's output is
    then garbage for that clip (3-5 % of the clips in a measurement loop: enc_repeat.py --mode check). Measurement
    scripts must use this instead of ttnn.copy(e, tin). (Our own attention, sdk, is immune.)"""
    hp = ttnn.from_torch(ttnn.to_torch(e).float(), dtype=tin.dtype, layout=ttnn.TILE_LAYOUT, pad_value=0.0)
    ttnn.copy_host_to_device_tensor(hp, tin)


def set_front_end(fid=ttnn.MathFidelity.LoFi, fp32=False, gelu_exact=False):
    """Numeric settings of tt-metal's conv front end (shipped: LoFi, 16-bit accumulation, approximate GELU)."""
    def conv_cfgs(device):
        c = ttnn.Conv1dConfig(weights_dtype=ttnn.bfloat16, shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
        return c, ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=fid, fp32_dest_acc_en=fp32, packer_l1_acc=False)
    F.get_conv_configs = conv_cfgs
    if not hasattr(ttnn, "_gelu_shipped"):
        ttnn._gelu_shipped = ttnn.gelu
    shipped = ttnn._gelu_shipped
    F.ttnn_gelu_exact = gelu_exact
    ttnn.gelu = (lambda x, **kw: shipped(x, **{"fast_and_approximate_mode": False, **kw})) if gelu_exact else shipped


# named settings: (encoder knobs, front-end settings)
HF2, HF4, LO = ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.LoFi
VARIANTS = {
    "stock":        ({}, {}),
    "qkv16":        (dict(qkv_dtype=ttnn.bfloat16), {}),
    "qkv_hifi2_32": (dict(qkv_cfg=(HF2, True)), {}),
    "qkv16_hifi2_32": (dict(qkv_dtype=ttnn.bfloat16, qkv_cfg=(HF2, True)), {}),
    "exp_exact":    (dict(exp_approx=False), {}),
    "sdpa32":       (dict(sdpa_fp32=True), {}),
    "mm32":         (dict(mm_fp32=True), {}),
    "gelu_exact":   (dict(gelu_exact=True), {}),
    "ln32":         (dict(ln_fp32=True), {}),
    "front_hifi4":  ({}, dict(fid=HF4, fp32=True, gelu_exact=True)),
    "ln32_mm32":    (dict(ln_fp32=True, mm_fp32=True), {}),
    "s32":          (dict(stream32=True, ln_fp32=True, mm_fp32=True), {}),
    "s32_all":      (dict(stream32=True, qkv_dtype=ttnn.bfloat16, qkv_cfg=(HF2, True), exp_approx=False, sdpa_fp32=True, mm_fp32=True,
                          gelu_exact=True, ln_fp32=True), dict(fid=HF4, fp32=True, gelu_exact=True)),
    "s32_all_hifi4": (dict(stream32=True, qkv_dtype=ttnn.bfloat16, qkv_cfg=(HF4, True), exp_approx=False, sdpa_fp32=True, sdpa_fid=HF4,
                           mm_fp32=True, mm_fid=HF4, gelu_exact=True, ln_fp32=True), dict(fid=HF4, fp32=True, gelu_exact=True)),
    "all":          (dict(qkv_dtype=ttnn.bfloat16, qkv_cfg=(HF2, True), exp_approx=False, sdpa_fp32=True, mm_fp32=True,
                          gelu_exact=True, ln_fp32=True), dict(fid=HF4, fp32=True, gelu_exact=True)),
    "all_hifi4":    (dict(qkv_dtype=ttnn.bfloat16, qkv_cfg=(HF4, True), exp_approx=False, sdpa_fp32=True, sdpa_fid=HF4, mm_fp32=True,
                          mm_fid=HF4, gelu_exact=True, ln_fp32=True), dict(fid=HF4, fp32=True, gelu_exact=True)),
    # speed: same number formats as ln32; residual stream block-sharded in L1, explicit
    # matmul configs, SDPA chunks 96/512, 32-bit accumulation in out_proj/fc2 (free with these configs)
    "fast":         (dict(ln_fp32=True, impl="shard", sq=96, sk=512, fp32_ops="out_proj/fc2"), {}),
    # + accuracy-changing: 8-bit weights in all four matmuls, tanh-form GELU fused into fc1
    "fast8":        (dict(ln_fp32=True, impl="shard", sq=96, sk=512, fp32_ops="out_proj/fc2", w8="qkv/out_proj/fc1/fc2",
                          gelu_op="GELU_TANH", gelu_p=None), {}),
    # + fc1 as our own program (enc_fc1.py): 32-bit accumulation, GELU hidden behind the matmul, HiFi3. No measurable
    # change of CER / WER against fast8 on 3,208 ja + 3,643 en clips
    "fast8k":       (dict(ln_fp32=True, impl="shard", sq=96, sk=512, fp32_ops="out_proj/fc2", w8="qkv/out_proj/fc1/fc2",
                          gelu_op="GELU_TANH", gelu_p=None, fc1k="hifi3"), {}),
    # the same at HiFi2: another 1.3 ms faster per utterance, Japanese CER +0.04 pt on the same clips (p ~ 0.01)
    "fast8k2":      (dict(ln_fp32=True, impl="shard", sq=96, sk=512, fp32_ops="out_proj/fc2", w8="qkv/out_proj/fc1/fc2",
                          gelu_op="GELU_TANH", gelu_p=None, fc1k=True), {}),
    # HiFi2 with the fc1 operands on the other sides: no activation bit is dropped (enc_fc1.py, swap). fc1 121 us
    # against 150 (HiFi3); no measurable change of CER / WER against fast8 or fast8k
    # on 3,208 ja + 3,643 en clips.
    "fast8t":       (dict(ln_fp32=True, impl="shard", sq=96, sk=512, fp32_ops="out_proj/fc2", w8="qkv/out_proj/fc1/fc2",
                          gelu_op="GELU_TANH", gelu_p=None, fc1k="swap"), {}),
    # + residual stream without its per-frame constant (dc) and add + layer norm as one program of ours
    # (enc_addnorm.py, an): 55 -> 17 us per layer for the two adds and two norms. No measurable change of CER / WER
    # against fast8t on 3,208 ja + 3,643 en clips.
    "fast8n":       (dict(ln_fp32=True, impl="shard", sq=96, sk=512, fp32_ops="out_proj/fc2", w8="qkv/out_proj/fc1/fc2",
                          gelu_op="GELU_TANH", gelu_p=None, fc1k="swap", dc=True, an=True), {}),
    # the same numbers bit for bit (ids identical to fast8n on all 6,851 clips), with the addition and the norm in
    # front of fc1 inside fc1's launch (enc_fc1.Fc1K.fused): 13.34 -> 13.27 ms. Default of sram_whisper.py.
    "fast8f":       (dict(ln_fp32=True, impl="shard", sq=96, sk=512, fp32_ops="out_proj/fc2", w8="qkv/out_proj/fc1/fc2",
                          gelu_op="GELU_TANH", gelu_p=None, fc1k="swap", dc=True, an="fc1"), {}),
    # + ONE multiplier pass in fc2 and out_proj with their weights rounded to the 5 bits that pass reads (r5), the
    # Q/K/V linear as our own program writing the attention's layout (enc_qkv.py, also one pass and r5), the attention
    # program merging its heads itself: 13.27 -> 11.3 ms. No measurable change of CER / WER against fast8f on 3,208 ja
    # + 3,643 en clips.
    "fast9":        (dict(ln_fp32=True, impl="shard", sq=96, sk=512, fp32_ops="out_proj/fc2", w8="qkv/out_proj/fc1/fc2",
                          gelu_op="GELU_TANH", gelu_p=None, fc1k="swap", dc=True, an="fc1", cat=True, qkvk=True,
                          fc1_fid=ttnn.MathFidelity.LoFi, op_fid=ttnn.MathFidelity.LoFi, r5="fc2/out_proj"), {}),
    # + fc1 in ONE pass (x @ W, r5 weights, 3-term bias), its GELU by kernels/gelu_p8.h (max error 1.6e-6, half the
    # SFPU time of the tanh form, one SFPU call per sub-block), and the 1/384 a pass cuts off a bfloat16 in0 given
    # back in the weights of fc1 and fc2 (g7; not Q/K/V: there the 8-bit packer adds the same amount): 11.3 -> 9.65 ms.
    "fast10":       (dict(ln_fp32=True, impl="shard", sq=96, sk=512, fp32_ops="out_proj/fc2", w8="qkv/out_proj/fc1/fc2",
                          gelu_op="GELU_TANH", gelu_p=None, fc1k="lofi", fc1g="p8", g7="fc1/fc2", dc=True, an="fc1", cat=True, qkvk=True,
                          fc1_fid=ttnn.MathFidelity.LoFi, op_fid=ttnn.MathFidelity.LoFi, r5="fc2/out_proj"), {}),
    # fast10 with the attention as our own programs (sdk): Q/K/V leave K and V complete in every core of a column
    # (enc_qkv.QkvS), the attention runs on them without pages or a row maximum, P @ [V | 1] in one multiplier pass
    # (enc_sdpa.SdpaK): 9.65 -> 8.32 ms, and a smaller error of the attention update (1.22 % instead of 1.41 %).
    # Three weight slots for fc1 (fc1ns; same bits): 8.18 ms.
    "fast11":       (dict(ln_fp32=True, impl="shard", sq=96, sk=512, fp32_ops="out_proj/fc2", w8="qkv/out_proj/fc1/fc2",
                          gelu_op="GELU_TANH", gelu_p=None, fc1k="lofi", fc1g="p8", g7="fc1/fc2/v/out_proj", dc=True, an="fc1", cat=True,
                          qkvk=True, sdk=True, fc1ns=3, fc1_fid=ttnn.MathFidelity.LoFi, op_fid=ttnn.MathFidelity.LoFi,
                          r5="fc2/out_proj"), {}),
    # fast11 with the first weight group of fc1 and of Q/K/V fetched ahead (pre: enc_fc1.Pre; same bits)
    "fast12":       (dict(ln_fp32=True, impl="shard", sq=96, sk=512, fp32_ops="out_proj/fc2", w8="qkv/out_proj/fc1/fc2",
                          gelu_op="GELU_TANH", gelu_p=None, fc1k="lofi", fc1g="p8", g7="fc1/fc2/v/out_proj", dc=True, an="fc1", cat=True,
                          qkvk=True, sdk=True, fc1ns=3, fc1_fid=ttnn.MathFidelity.LoFi, op_fid=ttnn.MathFidelity.LoFi,
                          r5="fc2/out_proj", pre=True), {}),
}


def resolve(spec):
    """"name" or "name+knob=value+knob=value" (values are Python expressions; LO/HF2/HF4/bf8/bf16 are defined)."""
    base, *extra = spec.split("+")
    knobs, front = VARIANTS[base]
    knobs = dict(knobs)
    env = dict(ttnn=ttnn, LO=LO, HF2=HF2, HF4=HF4, bf8=ttnn.bfloat8_b, bf16=ttnn.bfloat16, bf4=ttnn.bfloat4_b)
    for kv in extra:
        key, val = kv.split("=", 1)
        assert key in STOCK, key
        try:
            knobs[key] = eval(val, env)
        except (NameError, SyntaxError):
            knobs[key] = val          # bare word = string
    return knobs, front


def install(name):
    """Make tt-metal's generator use the named encoder variant (replaces the module-level encoder function)."""
    knobs, front = resolve(name)
    set_front_end(**front)
    ACTIVE.clear()
    ACTIVE.update({**STOCK, **knobs})
    if name != "stock":
        F.encoder = make_encoder(knobs)
