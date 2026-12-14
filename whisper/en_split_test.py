"""English table split hot (SRAM) / cold (DRAM): exactness against PyTorch fp32 and against one big table, and time.

python3 /work/en_split_test.py <ref.pt> [<ref.pt> ...]     (refs from layer_ref.py <wav> en <out.pt>)
Decoder built as sram_whisper.py builds it for --langs ja,en: Japanese table, image "ja"; English hot table over the
same bytes, image "en". Teacher-forced on each clip (layer inputs from PyTorch): logits [hot | cold] vs PyTorch fp32
logits restricted to the same tokens, and vs the same final vector times the whole English table as one DRAM matmul.
"""
import json, sys, time
import numpy as np
import torch
import ttnn
from transformers import GenerationConfig, WhisperForConditionalGeneration
import sram_decoder as S
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

REPO = "openai/whisper-large-v3-turbo"
gen = GenerationConfig.from_pretrained(REPO)
sup = set(gen.suppress_tokens)
keep_ja = [t for t in json.load(open("/work/vocab/keep_ja_100.json")) if t not in sup]
keep_en = [t for t in json.load(open("/work/vocab/keep_en_100.json")) if t not in sup]
score = np.load("/work/vocab/counts_en.npy").astype(np.float64)
score[[gen.eos_token_id] + list(gen.begin_suppress_tokens)] = np.inf
sd = WhisperForConditionalGeneration.from_pretrained(REPO, torch_dtype=torch.float32).state_dict()
sd = {k: v for k, v in sd.items() if k.startswith(("model.decoder.", "proj_out."))}
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE,
                            trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG


def pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])


def trace_time(fn, iters=150):
    fn(); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(iters + 20):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append(time.perf_counter() - t0)
    ttnn.release_trace(dev, tid)
    return float(np.median(ts[20:]))


def slope(fn, a=1, b=5):
    run = lambda n: (lambda: [fn() for _ in range(n)])
    return (trace_time(run(b)) - trace_time(run(a))) / (b - a)


try:
    dec = S.SramDecoder(dev, sd, keep_ja, dict(mm_fp32=1))
    tab_ja = dec.tab
    dec.arena.save("ja")
    tab_en = dec.add_table(keep_en, score)
    dec.arena.save("en")
    dec.use(tab_en)
    n_real_hot = int((~tab_en["pad"][:tab_en["n_hot"]]).sum())
    n_cold = len(tab_en["keep"]) - n_real_hot
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    print(f"INFO ja table {len(keep_ja)} -> {tab_ja['n_table']} columns; en {len(keep_en)} tokens: hot {n_real_hot} -> "
          f"{tab_en['n_hot']} columns in SRAM, cold {n_cold} -> {tab_en['n_table'] - tab_en['n_hot']} columns in DRAM; "
          f"free L1 per core {mv.total_bytes_free_per_bank} B", flush=True)
    cols = torch.tensor(tab_en["cols"])
    real = ~tab_en["pad"]
    hot_set = set(tab_en["keep"][:n_real_hot])
    # one big table (all English columns in the same order) in DRAM, same compute config
    nb = tab_en["n_table"]
    wbig = sd["proj_out.weight"].float()[cols].T.contiguous()
    Wbig = ttnn.from_torch(wbig.reshape(1, 1, S.DM, nb), dtype=S.BFP8, layout=S.TILE, device=dev, memory_config=DRAM)
    g = dev.compute_with_storage_grid_size()
    pcn = -(-nb // 32 // (g.x * g.y))
    big_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=g, in0_block_w=2, out_subblock_h=1,
                                                               out_subblock_w=max(d for d in (1, 2, 4) if pcn % d == 0), per_core_M=1,
                                                               per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)
    pos = ttnn.from_torch(torch.zeros(S.H, dtype=torch.int32), dtype=ttnn.int32, device=dev)
    set_pos = lambda t: ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((S.H,), t, dtype=torch.int32), dtype=ttnn.int32), pos)
    last = dec.layers[-1].r

    def final_vec(s):
        y = ttnn.layer_norm(s, residual_input_tensor=dec.c_final, weight=dec.gamma, bias=dec.beta, epsilon=1e-5,
                            program_config=dec.ln_pc, memory_config=last.ws(S.D), compute_kernel_config=dec.ln_k)
        yv = ttnn.reshard(y, dec.voc.ws(S.D)); ttnn.deallocate(y)
        return yv

    tot = dict(steps=0, same_ref=0, same_big=0, same_next=0, cold_ref=0, cold_dev=0, dsteps=0, dsame_ref=0, dcold=0)
    pccs, pccs_big, maxerr, maxerr_big, margins = [], [], [], [], []
    for path in sys.argv[1:]:
        ref = torch.load(path)
        dec.set_encoder(ref["enc"].float())
        xin, ids = ref["in0"].float(), ref["ids"]
        rl = ref["logits"].float()
        for t in range(xin.shape[0]):
            s = dec.layers[0].new_stream(xin[t]); set_pos(t)
            s, logits = dec.step(s, pos)
            lg = ttnn.to_torch(logits).float().reshape(-1, dec.n_table)[0]
            yv = final_vec(s)
            x = ttnn.sharded_to_interleaved(yv, L1)
            bo = ttnn.matmul(x, Wbig, program_config=big_pc, memory_config=L1, compute_kernel_config=dec.mm_k, dtype=S.BF16)
            lb = ttnn.to_torch(bo).float().reshape(-1, nb)[0]
            for z in (s, logits, yv, x, bo):
                ttnn.deallocate(z)
            r = rl[t][cols]
            a, b = lg[real], r[real]
            pccs.append(pcc(a, b)); maxerr.append(float((a - b).abs().max()))
            pccs_big.append(pcc(a, lb[real])); maxerr_big.append(float((a - lb[real]).abs().max()))
            i_dev = int(torch.where(real, lg, torch.tensor(-1e9)).argmax())
            i_big = int(torch.where(real, lb, torch.tensor(-1e9)).argmax())
            i_ref = int(torch.where(real, r, torch.tensor(-1e9)).argmax())
            tok = int(cols[i_dev])
            tot["steps"] += 1
            tot["same_ref"] += tok == int(cols[i_ref])
            tot["same_big"] += tok == int(cols[i_big])
            tot["cold_dev"] += tok not in hot_set
            tot["cold_ref"] += int(cols[i_ref]) not in hot_set
            if t >= 3:                               # steps that emit text (t < 3 predict the forced prompt tokens)
                tot["dsteps"] += 1
                tot["dsame_ref"] += tok == int(cols[i_ref])
                tot["dcold"] += tok not in hot_set
            if t + 1 < len(ids):
                tot["same_next"] += tok == ids[t + 1]
            top2 = b.topk(2).values
            margins.append(float(top2[0] - top2[1]))
    print(f"RES exactness, {len(sys.argv) - 1} clips, {tot['steps']} teacher-forced steps: argmax [hot|cold] = PyTorch fp32 argmax "
          f"(same token set) {tot['same_ref']}/{tot['steps']}; = one-big-table argmax {tot['same_big']}/{tot['steps']}; "
          f"= greedy transcript token {tot['same_next']}/{tot['steps'] - len(sys.argv) + 1}; chosen token in the cold part: "
          f"device {tot['cold_dev']}, PyTorch {tot['cold_ref']}; decoding steps only (t >= 3): argmax = PyTorch "
          f"{tot['dsame_ref']}/{tot['dsteps']}, chosen in cold {tot['dcold']}", flush=True)
    print(f"RES   logits vs PyTorch fp32: pcc min {min(pccs):.5f} mean {np.mean(pccs):.5f}, max abs error {max(maxerr):.3f} "
          f"(PyTorch top-1 margin min {min(margins):.2f}, median {np.median(margins):.2f})", flush=True)
    print(f"RES   logits vs one big DRAM table (same vector): pcc min {min(pccs_big):.6f}, max abs difference {max(maxerr_big):.4f}", flush=True)

    # ---- time: whole token (decoder step + logits to DRAM row major + argmax), Japanese vs English image -------------
    s1 = dec.layers[0].new_stream(xin[-1])
    stream0 = ttnn.sharded_to_interleaved(s1, DRAM)     # input in DRAM as in sram_whisper (L1 has ~no margin)
    ttnn.deallocate(s1)
    idx_out = ttnn.from_torch(torch.zeros((1, 1), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT).to(dev, DRAM)

    def tail(lgt, n):
        lg = ttnn.sharded_to_interleaved(lgt, L1) if lgt.memory_config().is_sharded() else lgt
        if lg is not lgt:
            ttnn.deallocate(lgt)
        rm = ttnn.to_layout(ttnn.reshape(lg, (1, 1, n)), ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        ttnn.deallocate(lg)
        i = ttnn.argmax(rm, dim=-1)
        ttnn.deallocate(rm)
        return i

    def token():
        s = ttnn.interleaved_to_sharded(stream0, dec.rings[0].ws(S.D))
        s, lgt = dec.step(s, pos)
        ttnn.deallocate(s)
        ttnn.deallocate(tail(lgt, dec.n_table))

    set_pos(30)
    res = {}
    for name, tab in (("ja", tab_ja), ("en", tab_en)):
        dec.arena.release(); dec.arena.restore(name); dec.use(tab)
        res[name] = slope(token, 1, 3)
    print(f"RES time per token (decoder step + logits to DRAM + argmax, position 30, slope of 1->3 tokens): "
          f"ja {res['ja']*1e6:.1f} us, en {res['en']*1e6:.1f} us, difference {(res['en'] - res['ja'])*1e6:.1f} us", flush=True)

    # ---- the logits part alone ------------------------------------------------------------------------------------
    x0 = torch.zeros(1, 1, 32, S.DM); x0[0, 0, 0] = torch.randn(S.DM)
    yv = ttnn.from_torch(x0[:, :, :1, :], dtype=S.BF16, layout=S.TILE, device=dev, memory_config=dec.voc.ws(S.D))

    def logits_only():
        ttnn.deallocate(tail(dec.vocab(yv), dec.n_table))

    def hot_only():
        for w, nw in dec.parts:
            o = ttnn.matmul(yv, w, program_config=dec.voc.gather_cfg(S.DM, nw), memory_config=dec.voc.ws(nw // dec.voc.n),
                            compute_kernel_config=dec.mm_k, dtype=S.BF16)
            ttnn.deallocate(ttnn.sharded_to_interleaved(o, L1)); ttnn.deallocate(o)

    def cold_only():
        x = ttnn.sharded_to_interleaved(yv, L1)
        ttnn.deallocate(ttnn.matmul(x, dec.cold, program_config=dec.tab["cold_pc"], memory_config=L1,
                                    compute_kernel_config=dec.mm_k, dtype=S.BF16))
        ttnn.deallocate(x)

    out = {}
    for name, tab in (("ja", tab_ja), ("en", tab_en)):
        dec.arena.release(); dec.arena.restore(name); dec.use(tab)
        out[name] = slope(logits_only, 2, 10)
        out[name + "_hot"] = slope(hot_only, 2, 10)
        if name == "en":
            out["cold"] = slope(cold_only, 2, 10)
            pieces = [ttnn.sharded_to_interleaved(ttnn.matmul(yv, w, program_config=dec.voc.gather_cfg(S.DM, nw),
                      memory_config=dec.voc.ws(nw // dec.voc.n), compute_kernel_config=dec.mm_k, dtype=S.BF16), L1) for w, nw in dec.parts]
            x = ttnn.sharded_to_interleaved(yv, L1)
            pieces.append(ttnn.matmul(x, dec.cold, program_config=dec.tab["cold_pc"], memory_config=L1, compute_kernel_config=dec.mm_k, dtype=S.BF16))
            out["concat"] = slope(lambda: ttnn.deallocate(ttnn.concat(pieces, dim=3, memory_config=L1)), 2, 10)
            for t in pieces + [x]:
                ttnn.deallocate(t)
    print(f"RES logits part alone (vocabulary matmul(s) [-> concat] -> row major DRAM -> argmax), slope 2->10: ja {out['ja']*1e6:.1f} us "
          f"(hot matmul + to interleaved {out['ja_hot']*1e6:.1f}), en {out['en']*1e6:.1f} us; en pieces: hot {len(dec.parts)} matmuls + to "
          f"interleaved {out['en_hot']*1e6:.1f} us, cold matmul incl. vector to interleaved {out['cold']*1e6:.1f} us, concat {out['concat']*1e6:.1f} us",
          flush=True)
except Exception as e:  # noqa
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "Out of Memory" in l), lines[0] if lines else repr(e))
    i = lines.index(msg) if msg in lines else 0
    print(f"ERR {type(e).__name__}: {' | '.join(lines[i:i+5])[:900]}", flush=True)
    import traceback
    print("ERR at:", [f"{fr.name}:{fr.lineno}" for fr in traceback.extract_tb(e.__traceback__)][-5:], flush=True)
ttnn.close_mesh_device(dev)
