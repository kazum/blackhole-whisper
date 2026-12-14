"""Decoder self attention with the key/value caches resident in SRAM, one head per core (kernels/sattn_*.cpp).

  cd /tt && python3 /work/sattn_probe.py [layer=0] [flag=NAME ...] [fid=hifi2|hifi4] [nostock]
Queries, keys and values of decoder layer `layer` on the reference clip (PyTorch hooks) for the first positions, then
synthetic rows with the same statistics up to position 255. Each position is one launch: the program stores the key and
value rows, attends over positions 0..pos and returns the result. Compared with exact softmax attention on the same
rows and with tt-metal's two cache updates + SDPA-decode (8-bit caches in DRAM), and timed inside a trace.
"""
import os, sys, time
import numpy as np
import torch
import ttnn
from transformers import WhisperForConditionalGeneration

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S
import fused as FU

A = dict(a.split("=") for a in sys.argv[1:] if "=" in a and not a.startswith("flag="))
FLAGS = tuple(a.split("=")[1] for a in sys.argv[1:] if a.startswith("flag=")) or FU.SA_FLAGS
L = int(A.get("layer", 0))
FID = {"hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4, "hifi3": ttnn.MathFidelity.HiFi3}[A.get("fid", "hifi2")]
BF16, BFP8, TILE = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.TILE_LAYOUT
H, D, T = S.H, S.D, FU.SA_T
pcc = lambda a, b: float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])
rel = lambda a, b: float((a - b).norm() / b.norm())

# ---- reference rows from PyTorch
ref = torch.load(os.path.join(HERE, "layer_ref/ja5.pt"))
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.float32).eval()
layer = model.model.decoder.layers[L]
cap = {}
for nm in ("q", "k", "v"):
    getattr(layer.self_attn, nm + "_proj").register_forward_hook(lambda m, i, o, nm=nm: cap.__setitem__(nm, o.detach()[0]))
layer.self_attn.out_proj.register_forward_pre_hook(lambda m, i: cap.__setitem__("a", i[0].detach()[0]))
ids = torch.as_tensor(ref["ids"]).long().reshape(1, -1)
with torch.no_grad():
    model.model.decoder(input_ids=ids, encoder_hidden_states=ref["enc"].float()[None])
TR = cap["q"].shape[0]
heads = lambda x: x.reshape(-1, H, D)                                   # [positions, H, D]


def attend(q, k, v, t):
    """Exact attention of position t over positions 0..t; q [H, D] already scaled, k/v [positions, H, D]."""
    s = torch.einsum("hd,phd->hp", q.double(), k[:t + 1].double())
    return torch.einsum("hp,phd->hd", torch.softmax(s, -1), v[:t + 1].double()).float(), float(s.abs().max())


t0 = TR // 2
errs = {sc: rel(attend(heads(cap["q"])[t0] * sc, heads(cap["k"]), heads(cap["v"]), t0)[0].reshape(-1), cap["a"][t0])
        for sc in (D ** -0.5, 1.0)}
SC = min(errs, key=errs.get)
torch.manual_seed(0)
rows = {}
for nm in ("q", "k", "v"):                                              # real rows, then resampled rows with noise
    real = heads(cap[nm]) * (SC if nm == "q" else 1.0)
    idx = torch.randint(0, TR, (T - TR,))
    rows[nm] = torch.cat([real, real[idx] + 0.3 * real.std() * torch.randn(T - TR, H, D)])
refs, smax = zip(*(attend(rows["q"][t], rows["k"], rows["v"], t) for t in range(T)))
print(f"INFO layer {L}: {TR} real positions + {T - TR} synthetic; my attention vs the HF hook: rel.err {errs[SC]:.2e} "
      f"(scale {SC:.3f} folded into q); largest |score| real {max(smax[:TR]):.1f}, all {max(smax):.1f}", flush=True)

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600, trace_region_size=64 << 20)


def trace_us(fn, reps=(40, 120), iters=25):
    fn(); ttnn.synchronize_device(dev)
    out = []
    for r in reps:
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(r):
            fn()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.synchronize_device(dev)
        ts = []
        for _ in range(iters):
            t = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append(time.perf_counter() - t)
        ttnn.release_trace(dev, tid)
        out.append(float(np.median(ts)))
    return (out[1] - out[0]) / (reps[1] - reps[0]) * 1e6


try:
    r0, r = S.Ring(dev, 10, 2, 0, 0), S.Ring(dev, 10, 2, 0, 2)          # layer ring (q/k/v arrive there), attention ring
    put = lambda host, dtype, mem: ttnn.from_torch(host, dtype=dtype, layout=TILE, device=dev, memory_config=mem)
    QKV = put(torch.zeros(1, 1, 1, 3 * H * D), BF16, r0.ws(3 * D))
    KC, VC = put(torch.zeros(1, H, D, T), BF16, r.hs(T, D)), put(torch.zeros(1, H, T, D), BF16, r.hs(D, T))
    one = torch.zeros(1, H, 32, 32); one[:, :, 0, 0] = 1.0
    MROW, ONE, ONES = (put(x, BF16, r.hs(32)) for x in (torch.zeros(1, H, 32, 32), one, torch.ones(1, H, 32, 32)))
    POS = ttnn.from_torch(torch.zeros(H, dtype=torch.int32), dtype=ttnn.int32, device=dev)
    peers = [dev.worker_core_from_logical_core(c) for c in r0.core_list]
    desc = FU.sattn(dev, r, peers, QKV, KC, VC, MROW, ONE, ONES, POS, fidelity=FID, flags=FLAGS)
    ours = lambda: ttnn.generic_op([KC, VC, POS, QKV], desc)
    print(f"INFO resident per core: keys {T * D * 2} B + values {T * D * 2} B (bfloat16, {T} positions)", flush=True)

    def load(t):
        x = torch.zeros(1, 1, 32, 3 * H * D)
        x[0, 0, 0] = torch.cat([rows[nm][t] for nm in ("q", "k", "v")], -1).reshape(-1)      # per head [q | k | v]
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(x[:, :, :1], dtype=BF16, layout=TILE), QKV)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((H,), t, dtype=torch.int32), dtype=ttnn.int32), POS)

    out_row = lambda t: ttnn.to_torch(t).float().reshape(-1, 3 * H * D)[0].reshape(H, 3 * D)[:, :D]
    stats = lambda e: f"rel.err mean {np.mean(e):.4f} max {np.max(e):.4f} (at position {int(np.argmax(e))})"

    e_ours = []
    for t in range(T):
        load(t); ours()
        e_ours.append(rel(out_row(QKV), refs[t]))
    raw = ttnn.to_torch(r0.view(QKV, (1, 1, 32, 3 * H * D), r0.ws(3 * D))).float().reshape(32, H, 3 * D)[:, :, :D]
    kc, vc = ttnn.to_torch(KC).float()[0], ttnn.to_torch(VC).float()[0]            # [H, 64, T], [H, T, 64]
    k_dev = kc.reshape(H, 2, 32, T // 32, 32).permute(0, 3, 2, 1, 4).reshape(H, T, D).permute(1, 0, 2)
    print(f"RES ours, {T} positions one after the other: {stats(e_ours)}; first {TR} (real rows): mean {np.mean(e_ours[:TR]):.4f} "
          f"max {np.max(e_ours[:TR]):.4f}", flush=True)
    print(f"RES   caches after the run: keys rel.err {rel(k_dev, rows['k']):.5f}, values rel.err "
          f"{rel(vc.permute(1, 0, 2), rows['v']):.5f}; result tile rows 1..31 max |v| {float(raw[1:].abs().max()):.3g}", flush=True)
    # rewind: an earlier position again, with stale rows after it in the caches
    for t in (40, 7):
        load(t); ours()
        print(f"RES   rewind to position {t}: rel.err {rel(out_row(QKV), refs[t]):.4f}", flush=True)

    if "nostock" not in sys.argv:
        zeros = lambda: ttnn.from_torch(torch.zeros(H, 1, S.T_SELF, D), dtype=BFP8, layout=TILE, device=dev,
                                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
        kd, vd = zeros(), zeros()
        at_k = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                                                      fp32_dest_acc_en=False, packer_l1_acc=False)
        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(r0.gx, r0.gy), sub_core_grids=r0.cores,
                                    exp_approx_mode=False, q_chunk_size=0, k_chunk_size=0)

        def stock():
            q, k, v = (r0.heads(QKV, tile_offset=2 * j) for j in range(3))
            ttnn.experimental.paged_update_cache(kd, k, update_idxs_tensor=POS, page_table=None)
            ttnn.experimental.paged_update_cache(vd, v, update_idxs_tensor=POS, page_table=None)
            return ttnn.transformer.scaled_dot_product_attention_decode(
                q, kd, vd, cur_pos_tensor=POS, scale=1.0, program_config=pc, compute_kernel_config=at_k, memory_config=r0.hs(D))

        e_st = []
        for t in range(T):
            load(t); o = stock()
            e_st.append(rel(ttnn.to_torch(o).float().reshape(H, -1, D)[:, 0], refs[t])); ttnn.deallocate(o)
        print(f"RES tt-metal (2 cache updates + SDPA-decode, 8-bit caches in DRAM): {stats(e_st)}; first {TR}: mean "
              f"{np.mean(e_st[:TR]):.4f} max {np.max(e_st[:TR]):.4f}", flush=True)

    for p in (0, 32, 100, 200, 255):
        load(p)
        line = f"RES time per launch at position {p:3d}: ours {trace_us(ours):6.2f} us"
        if "nostock" not in sys.argv:
            load(p)
            line += f" | tt-metal's three ops {trace_us(lambda: ttnn.deallocate(stock())):6.2f} us"
        print(line, flush=True)
except Exception as e:  # noqa
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+8])[:1800]}", flush=True)
    import traceback
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
