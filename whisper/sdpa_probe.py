"""Probe: one core's share of the encoder self-attention as our own compute kernel (compute only, operands resident).

  python3 /work/attn_stats.py 2 0,7,16,31        # once, host only: real q, k, v of some layers -> /work/cache
  cd /tt && python3 /work/sdpa_probe.py [layer=16] [fid=hifi2|lofi] [fv=lofi|hifi2] [p16] [out16] [r5k] [r5v] [c=28] [k1=40]
                                        [nopv|noexp|nonorm] [exp1] [pack1] [relu]
  fid   multiplier passes of the scores (Q @ K^T); fv: of the values (P @ V), default = fid
One core's share: 2 heads x 5 query tile rows (160 queries) against all 1500 keys; 4 cores, each with other heads and
query rows of the layer. kernels/sdpap_compute.cpp runs it REP times per launch; time per share = (launch with 9 -
launch with 1) / 8, each a trace slope. tt-metal's program takes 104 us for the whole op (data movement included).
  p16   P (the exp of the scores) kept as bfloat16 instead of 8-bit
  r5k / r5v   K / V rounded on the host to 5 significant bits (what one multiplier pass reads of in1)
  c     exp(score - c): scores up to c + 0.69 are in range (measured over 4 clips x 32 layers: -32 .. +20); above,
        the approximate exp saturates at 2; below c - 88 it returns negative values:
  relu  ... which the packer zeroes (its ReLU) when it packs P
"""
import os, sys, time
import numpy as np
import torch
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S
import enc_qkv

BF16, BFP8, TILE = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.TILE_LAYOUT
args = sys.argv[1:]
OPT = dict(a.split("=") for a in args if "=" in a)
LAYER = int(OPT.get("layer", 16))
FIDS = {"hifi2": 2, "hifi3": 3, "hifi4": 4, "lofi": 0}
FQ = FIDS[OPT.get("fid", "hifi2")]
FV = FIDS[OPT.get("fv", OPT.get("fid", "hifi2"))]
ODT = ttnn.bfloat16 if "out16" in args else ttnn.bfloat8_b
C = float(OPT.get("c", 28))
M, NH, ROWS = 5, 2, 1500
KT = -(-ROWS // 32)                    # 47 key tile rows
K1 = int(OPT.get("k1", 40))
PDT = BF16 if "p16" in args else BFP8
A_EXP, B_EXP = np.float32(256.0 * 1.4426950408889634), np.float32(32500.818359375)
BC = np.float32(B_EXP - A_EXP * np.float32(C))
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600, trace_region_size=64 << 20)
rel = lambda a, b: float((a - b).norm() / b.norm())


def trace_us(fn, reps=(10, 30), iters=15):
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


def exp_emu(s):
    """tt-metal's approximate exp with the constant moved by C: bits = int16(A s + BC) << 15, as float64"""
    i = torch.round(s.float() * float(A_EXP) + float(BC)).clamp(0, 32767).to(torch.int64)
    return torch.ldexp(1.0 + (i & 255).double() / 256.0, (i >> 8) - 127)


try:
    d = torch.load(f"/work/cache/attn_L{LAYER}.pt")
    r = S.Ring(dev, 2, 2, 0, 0)
    H = r.n
    pad = KT * 32 - ROWS
    heads = [[(2 * c + i) % 20 for i in range(NH)] for c in range(H)]
    rows0 = [c * 2 * M * 32 for c in range(H)]                     # query rows of core c: 320 c .. 320 c + 159
    q = torch.stack([torch.stack([d["q"][h, r0:r0 + M * 32] for h in hs]) for hs, r0 in zip(heads, rows0)])    # [H, NH, 160, 64]
    k = torch.stack([torch.stack([torch.nn.functional.pad(d["k"][h], (0, 0, 0, pad)) for h in hs]) for hs in heads])   # [H, NH, 1504, 64]
    v = torch.stack([torch.stack([torch.nn.functional.pad(d["v"][h], (0, 0, 0, pad)) for h in hs]) for hs in heads])
    true = torch.stack([torch.stack([torch.softmax(q[c, i].double() @ k[c, i, :ROWS].double().T, -1) @ v[c, i, :ROWS].double()
                                     for i in range(NH)]) for c in range(H)])                                    # [H, NH, 160, 64]
    if "r5k" in args:
        k = enc_qkv.round_bits(k, 5).float()
    if "r5v" in args:
        v = enc_qkv.round_bits(v, 5).float()
    put = lambda host, dtype, mem: ttnn.from_torch(host, dtype=dtype, layout=TILE, device=dev, memory_config=mem)
    # Q: [H, NH * 160, 64]; K: tile (h, i, kk) = tile (kk, i) of K -> [H, NH * 2 * 32, KT * 32]; V1: [H, NH * 1504, 96]
    Q = put(q.reshape(1, 1, H * NH * M * 32, 64), BFP8, r.hs(64, NH * M * 32))
    kl = k.reshape(H, NH, KT, 32, 2, 32).permute(0, 1, 4, 3, 2, 5).reshape(H, NH * 2 * 32, KT * 32)
    Kt = put(kl.reshape(1, 1, H * NH * 2 * 32, KT * 32), BFP8, r.hs(KT * 32, NH * 2 * 32))
    v1 = torch.zeros(H, NH, KT * 32, 96)
    v1[..., :64] = v
    v1[:, :, :ROWS, 64:] = 1.0
    V1 = put(v1.reshape(1, 1, H * NH * KT * 32, 96), BFP8, r.hs(96, NH * KT * 32))
    P = put(torch.zeros(1, 1, H * 32, KT * 32), PDT, r.hs(KT * 32, 32))
    OUT = put(torch.zeros(1, 1, H * M * 32, NH * 64), ODT, r.hs(NH * 64, M * 32))
    # the stored operands
    qs = ttnn.to_torch(Q).double().reshape(H, NH, M * 32, 64)
    ks = ttnn.to_torch(Kt).double().reshape(H, NH, 2, 32, KT, 32).permute(0, 1, 4, 3, 2, 5).reshape(H, NH, KT * 32, 64)
    vs = ttnn.to_torch(V1).double().reshape(H, NH, KT * 32, 96)[..., :64]
    sc = qs @ ks[:, :, :ROWS].transpose(-1, -2)
    ref = torch.softmax(sc, -1) @ vs[:, :, :ROWS]
    pe = exp_emu(sc)
    emu = (pe @ vs[:, :, :ROWS]) / pe.sum(-1, keepdim=True)
    print(f"RES layer {LAYER}, scores {OPT.get('fid', 'hifi2')}, values {OPT.get('fv', OPT.get('fid', 'hifi2'))}, P {'bfloat16' if PDT == BF16 else '8-bit'}, C {C:g}: scores {float(sc.min()):.1f} .. {float(sc.max()):.1f}; "
          f"exact attention on the stored operands vs on the float ones: rel {rel(ref, true):.5f}; with the approximate exp (host): "
          f"rel {rel(emu, ref):.5f} of the stored-operand result", flush=True)
    tcb = ttnn.cb_descriptor_from_sharded_tensor
    flags = [f for f, o in (("SP_NO_PV", "nopv"), ("SP_NO_EXP", "noexp"), ("SP_NO_NORM", "nonorm"), ("SP_EXP1", "exp1"),
                            ("SP_PACK1", "pack1"), ("SP_RELU", "relu")) if o in args]

    def desc(rep):
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False)
        kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/sdpap_compute.cpp", core_ranges=r.cores, compile_time_args=[],
                                    defines=[(f, "1") for f in flags],
                                    named_compile_time_args=[("cb_q", 0), ("cb_k", 1), ("cb_v", 2), ("cb_p", 3), ("cb_out", 4), ("m", M),
                                                             ("kt", KT), ("nh", NH), ("k1", K1), ("exp_bc", int(BC.view(np.uint32))),
                                                             ("fid_qk", FQ), ("fid_pv", FV)],
                                    runtime_args=[(c, [rep]) for c in r.core_list], config=cfg)]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[tcb(0, Q), tcb(1, Kt), tcb(2, V1), tcb(3, P), tcb(4, OUT)])

    ops = [Q, Kt, V1, P, OUT]
    d1, d9 = desc(1), desc(9)
    ttnn.generic_op(ops, d1)
    o = ttnn.to_torch(OUT).double().reshape(H, M * 32, NH, 64).permute(0, 2, 1, 3)        # [H, NH, 160, 64]
    bad = ~torch.isfinite(o)
    o = torch.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0)
    gain = lambda a, b: float((a * b).sum() / (b * b).sum()) - 1
    print(f"RES ours: non-finite {int(bad.sum())}; vs exact on the stored operands: rel.err {rel(o, ref):.5f} gain {gain(o, ref):+.5f}; "
          f"vs the host emulation of the approximate exp: rel {rel(o, emu):.5f}; vs exact on the float operands: rel.err {rel(o, true):.5f} "
          f"(per core {' '.join(f'{rel(o[c], true[c]):.4f}' for c in range(H))})", flush=True)
    if "notime" not in args:
        t1, t9 = trace_us(lambda: ttnn.generic_op(ops, d1)), trace_us(lambda: ttnn.generic_op(ops, d9))
        print(f"RES time: launch x1 {t1:7.1f} us, x9 {t9:7.1f} us -> {(t9 - t1) / 8:6.1f} us per core share (2 heads x {M} query tile rows)", flush=True)
except Exception as e:  # noqa
    import traceback
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = [l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l][:6] or lines[:4]
    print(f"ERR {type(e).__name__}: {' | '.join(msg)[:1800]}", flush=True)
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
