"""tt-metal's attention program on the cached q, k, v of one layer (attn_stats.py), the error measures of sdpa_probe.py.

  cd /tt && python3 /work/sdpa_ttm_err.py [layer=16] [variant=fast9] [qkv=8|16]
The program is called as the encoder variant calls it (chunk sizes, fidelity, accumulation, exp). References: exact
softmax attention on the float operands ("true") and on the operands as stored on the device.
"""
import sys
import torch
import ttnn
sys.path.insert(0, "/work")
import enc_variants as E

OPT = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
LAYER = int(OPT.get("layer", 16))
knobs, _ = E.resolve(OPT.get("variant", "fast9"))
knobs = {**E.STOCK, **knobs}
DT = ttnn.bfloat16 if OPT.get("qkv", "8") == "16" else ttnn.bfloat8_b
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600)
rel = lambda a, b: float((a - b).norm() / b.norm())
gain = lambda a, b: float((a * b).sum() / (b * b).sum()) - 1
try:
    d = torch.load(f"/work/cache/attn_L{LAYER}.pt")
    q, k, v = d["q"].float() * 8.0, d["k"].float(), d["v"].float()          # q without the scale, as the Q/K/V linear gives it
    att = lambda q_, k_, v_: torch.softmax((q_.double() / 8.0) @ k_.double().transpose(-1, -2), -1) @ v_.double()
    true = att(q, k, v)
    put = lambda t: ttnn.from_torch(t[None], dtype=DT, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    Q, K, V = put(q), put(k), put(v)
    ref = att(*(ttnn.to_torch(t).double()[0] for t in (Q, K, V)))
    g = dev.compute_with_storage_grid_size()
    a = ttnn.transformer.scaled_dot_product_attention(
        Q, K, V, scale=0.125, attn_mask=None, is_causal=False, program_config=E._sdpa_pc(g, knobs),
        compute_kernel_config=E.kcfg(dev, knobs["sdpa_fid"], knobs["sdpa_fp32"], approx=knobs["exp_approx"]),
        memory_config=ttnn.L1_MEMORY_CONFIG)
    o = ttnn.to_torch(a).double()[0]
    bad = ~torch.isfinite(o)
    o = torch.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"RES layer {LAYER}, {OPT.get('variant', 'fast9')}, q/k/v {OPT.get('qkv', '8')}-bit: exact attention on the stored operands vs on the float ones: rel {rel(ref, true):.5f}", flush=True)
    print(f"RES tt-metal: non-finite {int(bad.sum())}; output dtype {a.dtype}; vs exact on the stored operands: rel.err {rel(o, ref):.5f} gain {gain(o, ref):+.5f}; "
          f"vs exact on the float operands: rel.err {rel(o, true):.5f} gain {gain(o, true):+.5f}", flush=True)
    # the probe's cores: heads (2c, 2c + 1), query rows 320 c .. 320 c + 159
    sel = lambda t: torch.stack([t[[2 * c, 2 * c + 1], 320 * c:320 * c + 160] for c in range(4)])
    print(f"RES tt-metal on the probe's shares: vs stored {rel(sel(o), sel(ref)):.5f} gain {gain(sel(o), sel(ref)):+.5f}; vs float {rel(sel(o), sel(true)):.5f}", flush=True)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = [l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l][:6] or lines[:4]
    print(f"ERR {type(e).__name__}: {' | '.join(msg)[:1800]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
