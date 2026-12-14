"""Cross attention with keys/values resident in SRAM, one head per core, our own compute kernel (kernels/xattn_compute.cpp).

  cd /tt && python3 /work/xattn_probe.py [layer=0] [flag=NAME ...] [fid=hifi2|hifi4] [tdt=fp32|bf16]
Real data: queries, keys and values of decoder layer `layer` on the reference clip (PyTorch hooks). Compared with the
PyTorch attention output and with tt-metal's SDPA-decode op (keys/values in DRAM), and timed inside a trace.
"""
import os, sys, time
import numpy as np
import torch
import ttnn
from transformers import WhisperForConditionalGeneration

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S

A = dict(a.split("=") for a in sys.argv[1:] if "=" in a and not a.startswith("flag="))
FLAGS = [a.split("=")[1] for a in sys.argv[1:] if a.startswith("flag=")]
L = int(A.get("layer", 0))
FID = {"hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4, "hifi3": ttnn.MathFidelity.HiFi3}[A.get("fid", "hifi2")]
T_DT = {"fp32": ttnn.float32, "bf16": ttnn.bfloat16}[A.get("tdt", "fp32")]
BF16, BFP8, TILE = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.TILE_LAYOUT
H, D, S_ENC = S.H, S.D, S.S_ENC
CH, NCH = 8, 6
NK = CH * NCH                 # key tiles
SK = NK * 32                  # padded number of keys (1536)
TB = {BF16: 2048, BFP8: 1088, ttnn.float32: 4096}
CB_Q, CB_KT, CB_V, CB_KBIAS, CB_ONE, CB_ONES2, CB_OUT, CB_P, CB_T = range(9)


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def rel(a, b):
    return float((a - b).norm() / b.norm())


# ---- reference data from PyTorch
ref = torch.load(os.path.join(HERE, "layer_ref/ja5.pt"))
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.float32).eval()
layer = model.model.decoder.layers[L]
cap = {}
layer.encoder_attn.q_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("q", o.detach()))
layer.encoder_attn.out_proj.register_forward_pre_hook(lambda m, i: cap.__setitem__("a", i[0].detach()))
enc = ref["enc"].float()
ids = torch.as_tensor(ref["ids"]).long().reshape(1, -1)
with torch.no_grad():
    model.model.decoder(input_ids=ids, encoder_hidden_states=enc[None])
    k = layer.encoder_attn.k_proj(enc).reshape(S_ENC, H, D).permute(1, 0, 2)      # [H, S, D]
    v = layer.encoder_attn.v_proj(enc).reshape(S_ENC, H, D).permute(1, 0, 2)
q_all, a_all = cap["q"][0], cap["a"][0]                                             # [T, 1280]
T = q_all.shape[0]
scale = D ** -0.5


def torch_attn(q, sc):
    qh = q.reshape(H, 1, D)
    return (torch.softmax(qh @ k.transpose(1, 2) * sc, -1) @ v).reshape(-1)


# HF applies the scale either in q_proj's consumer or inside the attention; find which by matching its own output
t0 = T // 2
e_unscaled, e_scaled = rel(torch_attn(q_all[t0], scale), a_all[t0]), rel(torch_attn(q_all[t0], 1.0), a_all[t0])
SC = scale if e_unscaled < e_scaled else 1.0
smax = max(float((q_all[t].reshape(H, 1, D) @ k.transpose(1, 2) * SC).abs().max()) for t in range(T))
print(f"INFO layer {L}: {T} positions; my torch attention vs HF hook: rel.err {min(e_unscaled, e_scaled):.2e} "
      f"(scale applied {'here' if SC != 1.0 else 'already'}); largest |score| {smax:.1f}", flush=True)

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
    REMOTE = A.get("remote", "0") == "1"
    r0 = S.Ring(dev, 10, 2, 0, 0)                               # where the query lives ("layer ring")
    r = S.Ring(dev, 10, 2, 0, 2) if REMOTE else r0              # where keys/values live and attention runs
    if not REMOTE:
        FLAGS.append("XA_LOCAL")
    put = lambda host, dtype, mem: ttnn.from_torch(host, dtype=dtype, layout=TILE, device=dev, memory_config=mem)
    # resident keys / values (scale folded into the keys)
    kt = torch.zeros(1, H, D, SK); kt[0, :, :, :S_ENC] = (k * SC).transpose(1, 2)
    vv = torch.zeros(1, H, SK, D); vv[0, :, :S_ENC] = v
    KT, V = put(kt, BFP8, r.hs(SK, D)), put(vv, BFP8, r.hs(D, SK))
    kb = torch.zeros(1, H, 32, CH * 32); kb[0, :, 0, S_ENC - (NK - CH) * 32:] = -1.0e4
    KBIAS = put(kb[:, :, :1], BF16, r.hs(CH * 32))
    one = torch.zeros(1, H, 32, 32); one[:, :, 0, 0] = 1.0
    ONE = put(one, BF16, r.hs(32))
    o2 = torch.zeros(1, H, 32, 64); o2[:, :, :, :32 if "XA_SFPU_NORM" in FLAGS else 1] = 1.0
    ONES2 = put(o2, BFP8, r.hs(64))
    qhost = lambda t: (lambda x: x[:, :, :1])(torch.cat([q_all[t].reshape(1, H, 1, D), torch.zeros(1, H, 31, D)], 2))
    Q = put(qhost(t0), BF16, r0.hs(D))
    OUT = put(torch.zeros(1, H, 1, D), BF16, r0.hs(D))          # zero-initialised: only tile row 0 is ever written
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    print(f"INFO resident per core: keys {NK * 2 * TB[BFP8]} B + values {NK * 2 * TB[BFP8]} B; free L1 per core {mv.total_bytes_free_per_bank}", flush=True)

    cb = lambda i, dt, n: ttnn.CBDescriptor(total_size=n * TB[dt], core_ranges=r.cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=TB[dt])])
    tcb = ttnn.cb_descriptor_from_sharded_tensor
    cbs = [tcb(CB_KT, KT), tcb(CB_V, V), tcb(CB_KBIAS, KBIAS), tcb(CB_ONE, ONE), tcb(CB_ONES2, ONES2),
           cb(CB_P, BF16, NK), cb(CB_T, T_DT, 3)]
    cbs += [cb(CB_Q, BF16, 2), cb(CB_OUT, BF16, 2)] if REMOTE else [tcb(CB_Q, Q), tcb(CB_OUT, OUT)]
    named = [("cb_q", CB_Q), ("cb_kt", CB_KT), ("cb_v", CB_V), ("cb_kbias", CB_KBIAS), ("cb_one", CB_ONE),
             ("cb_ones2", CB_ONES2), ("cb_out", CB_OUT), ("cb_p", CB_P), ("cb_t", CB_T), ("n_chunks", NCH), ("chunk", CH)]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=FID, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True)
    kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/xattn_compute.cpp", core_ranges=r.cores, compile_time_args=[],
                                named_compile_time_args=named, defines=[(f, "1") for f in FLAGS],
                                runtime_args=[(c, [0]) for c in r.core_list], config=cfg)]
    if REMOTE:
        peers = [dev.worker_core_from_logical_core(c) for c in r0.core_list]
        kd.append(ttnn.KernelDescriptor(
            kernel_source=f"{HERE}/kernels/xattn_io.cpp", core_ranges=r.cores, compile_time_args=[],
            named_compile_time_args=[("cb_q", CB_Q), ("cb_out", CB_OUT)],
            runtime_args=[(c, [p.x, p.y, Q.buffer_address(), OUT.buffer_address()]) for c, p in zip(r.core_list, peers)],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default,
                                                     noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)))
    desc = ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)
    io = [Q, KT, V, KBIAS, ONE, ONES2, OUT]
    ours = lambda: ttnn.generic_op(io, desc)

    # tt-metal's op on the same data: keys/values 8-bit in DRAM, 256-key chunks (as the decoder uses it)
    zeros = lambda: ttnn.from_torch(torch.zeros(H, 1, S.S_PAD, D), dtype=BFP8, layout=TILE, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    kx, vx = zeros(), zeros()
    for src, dst in ((k, kx), (v, vx)):
        pad = torch.zeros(H, 1, S.S_PAD, D); pad[:, 0, :S_ENC] = src
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pad, dtype=BFP8, layout=TILE), dst)
    pos_x = ttnn.from_torch(torch.full((H,), S_ENC - 1, dtype=torch.int32), dtype=ttnn.int32, device=dev)
    at_k = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                                                  fp32_dest_acc_en=False, packer_l1_acc=False)
    pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(r0.gx, r0.gy), sub_core_grids=r0.cores, exp_approx_mode=False,
                                q_chunk_size=0, k_chunk_size=256)
    Qs = ttnn.from_torch(qhost(t0), dtype=BF16, layout=TILE, device=dev, memory_config=r0.hs(D))
    stock = lambda: ttnn.transformer.scaled_dot_product_attention_decode(
        Qs, kx, vx, cur_pos_tensor=pos_x, scale=scale if SC != 1.0 else 1.0, program_config=pc, compute_kernel_config=at_k,
        memory_config=r0.hs(D))

    rows = []
    for t in list(range(0, T, 4)) + [T - 1]:
        want = a_all[t]
        for dst in (Q, Qs):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(qhost(t), dtype=BF16, layout=TILE), dst)
        ours()
        full = ttnn.to_torch(OUT).float()
        got = full.reshape(H, -1, D)[:, 0].reshape(-1) if full.numel() != H * D else full.reshape(-1)
        if t == t0:      # padding rows of the result tiles: read the raw 32-row tiles through a second view
            raw = ttnn.to_torch(r0.view(OUT, (1, H, 32, D), r0.hs(D))).float().reshape(H, 32, D)
            print(f"INFO result tile rows 1..31: max |value| {float(raw[:, 1:].abs().max()):.3g}", flush=True)
        s = stock()
        st = ttnn.to_torch(s).float().reshape(-1)[:H * D]
        ttnn.deallocate(s)
        rows.append((rel(got, want), pcc(got, want), rel(st, want), pcc(st, want), float(torch.isfinite(got).all())))
    a = np.array(rows)
    print(f"RES layer {L}, {len(rows)} positions, flags {FLAGS}, fidelity {A.get('fid', 'hifi2')}: ours rel.err mean {a[:,0].mean():.4f} max {a[:,0].max():.4f} "
          f"PCC min {a[:,1].min():.5f} | stock SDPA rel.err mean {a[:,2].mean():.4f} max {a[:,2].max():.4f} PCC min {a[:,3].min():.5f} | finite {a[:,4].min():.0f}", flush=True)

    def stock_run():
        ttnn.deallocate(stock())
    print(f"RES time per launch: ours {trace_us(ours):.2f} us" + ("" if "nostock" in sys.argv else f" | stock SDPA-decode (keys/values in DRAM) {trace_us(stock_run):.2f} us"), flush=True)
except Exception as e:  # noqa
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+6])[:1400]}", flush=True)
    import traceback
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
