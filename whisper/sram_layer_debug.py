"""Where inside the SRAM layer does the error against PyTorch come from? Compares device intermediates of one layer
with a torch fp32 chain built from the same folded parameters.   python3 sram_layer_debug.py <ref.pt> <layer> [opts]"""
import sys
import numpy as np
import torch
import ttnn
from transformers import WhisperForConditionalGeneration
import sram_decoder as S

ref = torch.load(sys.argv[1]); li = int(sys.argv[2])
opts = dict(cross_chunk=256, split_fc2=True)
for a in sys.argv[3:]:
    k, v = a.split("="); opts[k] = {"hifi4": ttnn.MathFidelity.HiFi4, "hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi, "bf16": S.BF16, "bfp8": S.BFP8}.get(v, int(v) if v.isdigit() else v)
sd = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.float32).state_dict()
c = torch.zeros(S.DM)
for i in range(li + 1):
    f = S.fold_layer(sd, i, c); c = f["c"][3]
xin = ref[f"in{li}"].float(); enc = ref["enc"].float(); T = xin.shape[0]
H, D = S.H, S.D
ln = lambda v: torch.nn.functional.layer_norm(v, (S.DM,), eps=1e-5)
# torch chain with the folded parameters (all positions at once)
R = {}
R["z1"] = ln(xin)
R["qkv"] = R["z1"] @ f["w_qkv"] + f["b_qkv"]
qkv = R["qkv"].reshape(T, H, 3, D)
q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
att = torch.einsum("thd,uhd->htu", q, k) * D ** -0.5
att = att.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1)[None], float("-inf")).softmax(-1)
R["a1"] = torch.einsum("htu,uhd->thd", att, v).reshape(T, -1)
R["o1"] = R["a1"] @ f["w_o"]
x1 = xin + R["o1"] + (f["c"][1] - f["c"][0])
R["z2"] = ln(x1)
R["q2"] = R["z2"] @ f["w_cq"] + f["b_cq"]
ke = (enc @ f["w_ck"]).reshape(-1, H, D); ve = (enc @ f["w_cv"] + f["b_cv"]).reshape(-1, H, D)
att2 = (torch.einsum("thd,shd->hts", R["q2"].reshape(T, H, D), ke) * D ** -0.5).softmax(-1)
R["a2"] = torch.einsum("hts,shd->thd", att2, ve).reshape(T, -1)
R["o2"] = R["a2"] @ f["w_co"]
x2 = x1 + R["o2"] + (f["c"][2] - f["c"][1])
R["z3"] = ln(x2)
R["h_pre"] = R["z3"] @ f["w_fc1"]
R["h"] = torch.nn.functional.gelu(R["h_pre"] + f["b_fc1"])
x3 = x2 + R["h"] @ f["w_fc2"] + (f["c"][3] - f["c"][2])
print("INFO torch chain vs HF layer output: max abs diff", float((x3 - ref[f"out{li}"].float()).abs().max()), flush=True)
print("INFO stream stats: |x| max", float(xin.abs().max()), "rms", float(xin.pow(2).mean().sqrt()),
      "| dims with |x|>20:", int((xin.abs().max(0).values > 20).sum()), flush=True)

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=0, trace_region_size=1 << 20)
L = S.SramLayer(dev, S.Ring(dev), f, opts)
L.set_encoder(enc)
pos = ttnn.from_torch(torch.zeros(H, dtype=torch.int32), dtype=ttnn.int32, device=dev)
err = {k: [] for k in R}; err["out"] = []
for t in range(T):
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((H,), t, dtype=torch.int32), dtype=ttnn.int32), pos)
    s = L.new_stream(xin[t]); L.dbg = {}
    L.step(s, pos)
    got = L.read_stream(s); ttnn.deallocate(s)
    for k_ in R:
        g, r_ = L.dbg[k_], R[k_][t]
        if k_ == "h_pre":
            pass
        err[k_].append(float((g - r_).norm() / r_.norm()))
    err["out"].append(float((got - x3[t]).norm() / (x3[t] - xin[t]).norm()))
print(f"RES layer {li} {sys.argv[3:]}: " + " ".join(f"{k_}={np.mean(v_)*100:.2f}" for k_, v_ in err.items()) + "  (% error, mean)")
ttnn.close_mesh_device(dev)
