"""Cross attention with four score rows per tile (kernels/xattn4_*.cpp) against the one-row program (kernels/xattn_*.cpp).

  cd /tt && python3 /work/xattn4_probe.py [layer=0] [flag=NAME ...]
Real queries, keys and values of decoder layer `layer` on the reference clip (PyTorch hooks); both programs fetch the
query from another ring and write the result back. Error against PyTorch's attention output; time inside a trace.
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
FLAGS = tuple(a.split("=")[1] for a in sys.argv[1:] if a.startswith("flag=")) or ("XA_ROW_MOP",)
L = int(A.get("layer", 0))
BF16, BFP8, TILE = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.TILE_LAYOUT
H, D, S_ENC, SK = S.H, S.D, S.S_ENC, FU.XA_KEYS
pcc = lambda a, b: float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])
rel = lambda a, b: float((a - b).norm() / b.norm())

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
q_all, a_all = cap["q"][0], cap["a"][0]
T, SC = q_all.shape[0], D ** -0.5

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
    r0, r = S.Ring(dev, 10, 2, 0, 0), S.Ring(dev, 10, 2, 0, 2)
    put = lambda host, dtype, mem: ttnn.from_torch(host, dtype=dtype, layout=TILE, device=dev, memory_config=mem)
    kt = torch.zeros(1, H, D, SK); kt[0, :, :, :S_ENC] = (k * SC).transpose(1, 2)
    vv = torch.zeros(1, H, SK, D); vv[0, :, :S_ENC] = v
    KT, V = put(kt, BFP8, r.hs(SK, D)), put(vv, BFP8, r.hs(D, SK))
    n = FU.XA_CHUNK * 32
    kb = torch.zeros(1, H, 32, n); kb[0, :, 0, S_ENC - (SK - n):] = -1.0e4
    one = torch.zeros(1, H, 32, 32); one[:, :, 0, 0] = 1.0
    o2 = torch.zeros(1, H, 32, 64); o2[:, :, :, :32] = 1.0
    c1 = dict(kbias=put(kb[:, :, :1], BF16, r.hs(n)), one=put(one, BF16, r.hs(32)), ones2=put(o2, BFP8, r.hs(64)))
    c4 = FU.xattn4_consts(lambda host, dtype, w: put(host, dtype, r.hs(w)), H, S_ENC)
    Q = put(torch.zeros(1, 1, 1, H * D), BF16, r0.ws(D))
    peers = [dev.worker_core_from_logical_core(c) for c in r0.core_list]
    d1 = FU.xattn(dev, r, peers, Q, KT, V, c1["kbias"], c1["one"], c1["ones2"])
    d4 = FU.xattn4(dev, r, peers, Q, KT, V, c4, flags=FLAGS)
    progs = {"one row per tile": lambda: ttnn.generic_op([KT, V, Q], d1), "four rows per tile": lambda: ttnn.generic_op([KT, V, Q], d4)}

    def load(t):
        x = torch.zeros(1, 1, 32, H * D); x[0, 0, 0] = q_all[t]
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(x[:, :, :1], dtype=BF16, layout=TILE), Q)

    ts = list(range(0, T, max(1, T // 10)))[:10]
    res = {}
    for name, fn in progs.items():
        errs, outs = [], []
        for t in ts:
            load(t); fn()
            o = ttnn.to_torch(Q).float().reshape(-1)
            errs.append(rel(o, a_all[t])); outs.append(o)
        raw = ttnn.to_torch(r0.view(Q, (1, 1, 32, H * D), r0.ws(D))).float().reshape(32, -1)
        res[name] = torch.stack(outs)
        print(f"RES layer {L}, {name}: rel.err vs PyTorch mean {np.mean(errs):.4f} max {np.max(errs):.4f}; finite "
              f"{bool(torch.isfinite(res[name]).all())}; q tile rows 1..31 max |v| {float(raw[1:].abs().max()):.3g}", flush=True)
    a, b = res.values()
    print(f"RES the two programs against each other: rel.diff {rel(b, a):.5f}, max abs diff {float((a - b).abs().max()):.4f}", flush=True)
    for name, fn in progs.items():
        load(ts[0])
        print(f"RES time per launch, {name}: {trace_us(fn):.2f} us", flush=True)
except Exception as e:  # noqa
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "error:" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+8])[:1800]}", flush=True)
    import traceback
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-4:], flush=True)
ttnn.close_mesh_device(dev)
