"""tt-metal's attention op and the rows that pad a sequence to whole tiles: does their content reach the result?

  cd /tt && python3 /work/sdpa_pad_test.py [s=1500] [heads=4] [dtype=bf16|bfp8] [sq=96] [sk=512] [default_pc]
Random q, k, v [1, heads, s, 64]; s = 1500 leaves 4 padding rows in the last tile. The op runs with the padding rows
of ONE operand set to a value (from_torch(pad_value=...)); every result is compared, on its s real rows, with the one
where all padding is zero and with the exact attention on the stored operands.
"""
import sys
import torch
import ttnn

OPT = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
S, H = int(OPT.get("s", 1500)), int(OPT.get("heads", 4))
DT = ttnn.bfloat8_b if OPT.get("dtype", "bf16") == "bfp8" else ttnn.bfloat16
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600)
rel = lambda a, b: float((a - b).norm() / b.norm())
try:
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, H, S, 64) for _ in range(3))
    g = dev.compute_with_storage_grid_size()
    kw = {}
    if "default_pc" not in sys.argv:
        kw["program_config"] = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(g.x, g.y), q_chunk_size=int(OPT.get("sq", 96)),
                                                      k_chunk_size=int(OPT.get("sk", 512)), exp_approx_mode=False)
    put = lambda t, pv: ttnn.from_torch(t, dtype=DT, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG, pad_value=pv)

    def run(pq, pk, pvv):
        Q, K, V = put(q, pq), put(k, pk), put(v, pvv)
        a = ttnn.transformer.scaled_dot_product_attention(Q, K, V, scale=0.125, attn_mask=None, is_causal=False,
                                                          memory_config=ttnn.L1_MEMORY_CONFIG, **kw)
        o = ttnn.to_torch(a).double()[0][:, :S]
        st = [ttnn.to_torch(t).double()[0] for t in (Q, K, V)]
        for t in (Q, K, V, a):
            ttnn.deallocate(t)
        return o, st

    o0, st = run(0.0, 0.0, 0.0)
    exact = torch.softmax((st[0] * 0.125) @ st[1].transpose(-1, -2), -1) @ st[2]
    print(f"PAD s={S} heads={H} {DT}: all padding zero: error vs the exact attention {rel(o0, exact):.4f}, finite {bool(torch.isfinite(o0).all())}", flush=True)
    for val in (1.0, 100.0, 1.0e4, 1.0e10, 3.0e38, float("inf"), float("-inf"), float("nan")):
        row = []
        for name, args in (("q", (val, 0.0, 0.0)), ("k", (0.0, val, 0.0)), ("v", (0.0, 0.0, val))):
            o, _ = run(*args)
            fin = torch.isfinite(o)
            oc = torch.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0)
            row.append(f"{name}: {rel(oc, o0):.3g}" + ("" if fin.all() else f" ({int((~fin).sum())} non-finite of {o.numel()})"))
        print(f"PAD   padding rows = {val:g}: change of the {S} real rows of the result -> " + "   ".join(row), flush=True)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    print(f"ERR {type(e).__name__}: {' | '.join(lines[:4])[:800]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-6:], flush=True)
ttnn.close_mesh_device(dev)
