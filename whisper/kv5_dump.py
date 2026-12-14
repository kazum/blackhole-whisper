"""K/V bytes as the decoder reads them, per clip, for one kv_mode (compare two runs with kv5_cmp.py).
  cd /tt && timeout 1500 python3 /work/kv5_dump.py v4|v5 /work/cer_debug/x.pt [n_per_language]
Pipeline setup (FE_SHORT=1, l1_small 8192, encoder fast12, EncPipe trace, ARENA_RD=2 restore that reads the staged
results into the views). Clips of fleurs_ja and fleurs_en sorted by length: the 5 shortest, the 5 longest and the rest
spread evenly, n per language. After each w.encode(): sha256 of the stored bytes of the 8 staged DRAM results
(bfloat8_b pages read back raw: kernels/kv5_raw.cpp) and of the float32 bits of the 8 resident views (layer.kt / layer.vt
of the 4 decoder layers, which the restore program fills with raw copies of the staged pages)."""
import hashlib, json, os, sys
os.environ.setdefault("FE_SHORT", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import soundfile as sf
import torch
import ttnn
import sram_whisper as SW
from enc_pipe import EncPipe
from feat_fast import FastLogMel
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

mode, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 45
os.environ["ENC_KV"] = mode
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)


def digest(t):
    """float32 bits of the decoded values (a view: sharded L1 - its bytes are a raw copy of the staged tensor's)"""
    b = ttnn.to_torch(t).float().contiguous().view(torch.int32).numpy()
    return hashlib.sha256(b.tobytes()).hexdigest()[:24], b.nbytes


def raw_digest(t):
    """sha256 of the stored bytes of a DRAM interleaved tensor (pages copied into a uint32 row-major tensor on the
    device by kernels/kv5_raw.cpp)"""
    page = t.buffer_page_size()
    n = t.buffer_num_pages()
    assert page % 4 == 0
    d = ttnn.allocate_tensor_on_device(ttnn.TensorSpec([n, page // 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG), dev)
    c = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    kd = [ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/kv5_raw.cpp", core_ranges=c,
                                compile_time_args=list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
                                + list(ttnn.TensorAccessorArgs(d).get_compile_time_args()),
                                named_compile_time_args=[("cb", 0), ("page", page)],
                                runtime_args=[(ttnn.CoreCoord(0, 0), [n, t.buffer_address(), d.buffer_address()])],
                                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default, noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC))]
    cb = ttnn.CBDescriptor(total_size=page, core_ranges=c,
                           format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=page)])
    ttnn.generic_op([t, d], ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=[cb]))
    b = ttnn.to_torch(d).contiguous().numpy()
    ttnn.deallocate(d)
    return hashlib.sha256(b.tobytes()).hexdigest()[:24], b.nbytes


try:
    import enc_variants
    enc_variants.install("fast12")
    w = SW.SramWhisper(dev, "ja", json.load(open("/work/vocab/keep_ja_100.json")), {}, lookahead=2)
    w.drain = False
    w.feat_fast = FastLogMel(w.proc.feature_extractor)
    pipe = w.enc_pipe = EncPipe(w)
    print("INFO kv_mode", pipe.kv_mode, flush=True)
    pick = []
    for lang in ("ja", "en"):
        meta = json.load(open(f"/work/fleurs_{lang}/meta.json"))
        ps = sorted(((sf.info(f"/work/fleurs_{lang}/{m['file']}").frames, f"/work/fleurs_{lang}/{m['file']}") for m in meta))
        idx = list(range(5)) + list(range(len(ps) - 5, len(ps)))
        rest = [i for i in range(5, len(ps) - 5)]
        k = n - 10
        idx += [rest[round(j * (len(rest) - 1) / max(1, k - 1))] for j in range(k)]
        pick += [ps[i] for i in sorted(set(idx))]
    out = dict(mode=mode, clips=[])
    for i, (fr, p) in enumerate(pick):
        audio = sf.read(p, dtype="float32")[0]
        w.encode(audio)
        ttnn.synchronize_device(dev)
        views = [digest(t) for l in w.dec.layers for t in (l.kt, l.vt)]
        staged = [raw_digest(y) for y, _ in pipe.staged]
        out["clips"].append(dict(p=p, frames=fr, m=pipe.next_m, views=views, staged=staged))
        print(f"CLIP {i} {p.split('/')[-2][-2:]}:{p.split('/')[-1]} samples {fr} m {pipe.next_m} view0 {views[0][0]} staged0 {staged[0][0]} raw bytes {staged[0][1]}", flush=True)
    torch.save(out, dst)
    print(f"DONE {len(pick)} clips -> {dst}", flush=True)
except Exception:
    import traceback
    traceback.print_exc()
ttnn.close_mesh_device(dev)
