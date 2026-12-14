"""Probe: dispatcher time stamps around trace replays. Needs the instrumented runtime copy (patch
tt-metal-dev/patches/0001-tm-dispatch-stamps.patch): TT_METAL_RUNTIME_ROOT=<patched runtime copy>
TT_METAL_CACHE=<its own cache>.

  cd /tt && env ... python3 /work/stamp_probe.py <out.pt> [pipe=ja] [n=60]
Finds the dispatch core from a worker's go message (kernels/gomsg_dm.cpp), checks the log header, then for each case
queues n replays back to back (as replay_probe.py / gapx.py do), synchronizes and saves the raw dispatch_d and
dispatch_s logs (tag, tick) of that case. Cases: synthetic traces of 1 and 2 copies of a 100-core program (unique
arguments, 10 CBs, a 20 us spin; kernels/rp_*.cpp), plain / + record_event / + from_device + record_event; with
pipe=<lang>, also the pipeline's one- and two-step token traces (as gapx.py), plain and + read + event.
Analysis: on the host, from the saved logs.
"""
import json, os, sys, time
import numpy as np
import torch
import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sram_decoder as S

out_path = sys.argv[1]
args = sys.argv[2:]
opt = lambda name, d, cast=str: next((cast(a_[len(name) + 1:]) for a_ in args if a_.startswith(name + "=")), d)
N = opt("n", 60, int)
PIPE = opt("pipe", "")
SYN = opt("syn", 1, int)
SPIN = 27000
LOG, NE = 0x150000, 8192
U32, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192, trace_region_size=200 << 20)
R = S.Ring(dev, 10, 10, 0, 0)
DM = lambda p: ttnn.DataMovementConfigDescriptor(
    processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[p],
    noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[p], noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)
CFG = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True,
                                   dst_full_sync_en=False)
small = ttnn.from_torch(torch.zeros(2, 16, dtype=torch.int32), dtype=U32, layout=RM).to(dev, ttnn.DRAM_MEMORY_CONFIG)
res = dict(cases={})
try:
    # 1. where the dispatch core is: the go message of a worker carries it
    one = S.Ring(dev, 1, 1, 0, 0)
    gbuf = ttnn.from_torch(torch.zeros(1, 1, 32, 64, dtype=torch.int32), dtype=U32, layout=RM, device=dev,
                           memory_config=one.hs(64, 32))
    gk = ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/gomsg_dm.cpp", core_ranges=one.cores, compile_time_args=[],
                               named_compile_time_args=[], defines=[], config=DM(0),
                               common_runtime_args=[gbuf.buffer_address()])
    ttnn.generic_op([gbuf, gbuf], ttnn.ProgramDescriptor(kernels=[gk], semaphores=[], cbs=[]))
    ttnn.synchronize_device(dev)
    g = (ttnn.to_torch(gbuf).to(torch.int64).reshape(-1)[:12] & 0xffffffff).tolist()
    masters = {((w >> 8) & 0xff, (w >> 16) & 0xff) for w in g[:8] if w}
    print(f"INFO go slots {[hex(w) for w in g[:8]]} my xy {g[8]},{g[9]} index {g[10]} rd_ptr {g[11]} -> dispatch {masters}",
          flush=True)
    res["gomsg"] = g
    hdr = None
    for (x, y) in masters:
        b = ttnn.cluster.read_from_core(0, x, y, LOG, 24)
        h = np.frombuffer(b, dtype=np.uint32)
        print(f"INFO header at ({x},{y}): {[hex(int(v)) for v in h]}", flush=True)
        if int(h[0]) == 0x544D5354:
            hdr = (x, y)
    assert hdr is not None, "no stamp log found (instrumented runtime not in use?)"
    res["dispatch_xy"] = hdr

    def logs():
        x, y = hdr
        h = np.frombuffer(ttnn.cluster.read_from_core(0, x, y, LOG, 24), dtype=np.uint32).copy()
        d = np.frombuffer(ttnn.cluster.read_from_core(0, x, y, LOG + 0x100, 8 * NE), dtype=np.uint32).reshape(NE, 2).copy()
        s = np.frombuffer(ttnn.cluster.read_from_core(0, x, y, LOG + 0x10100, 8 * NE), dtype=np.uint32).reshape(NE, 2).copy()
        return dict(h=h, d=d, s=s)

    LOGW = 2048                                   # worker log: words per core ([0] count, then (start, end) pairs)
    if SYN:
        zl = torch.zeros(1, 1, R.n * 32, 64, dtype=torch.int32)
        wlog = ttnn.from_torch(zl, dtype=U32, layout=RM, device=dev, memory_config=R.hs(64, 32))
        wlog_h = ttnn.from_torch(zl, dtype=U32, layout=RM)
    ttnn.deallocate(gbuf)

    def case(name, tid, mode, read_t=None, wl=False, kk=1):
        ttnn.synchronize_device(dev)
        if wl:
            ttnn.copy_host_to_device_tensor(wlog_h, wlog)
            ttnn.synchronize_device(dev)
        before = logs()
        pend = []
        t0 = time.perf_counter()
        for j in range(N):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            if mode == 3:                                 # TOK_RD=poll: wait for the tokens of the replay two behind
                if j >= 2:
                    for s_ in range(kk):
                        w._poll(40 + (j - 2) * kk + s_)
            elif mode:
                pend.append((ttnn.from_device(read_t if read_t is not None else small, blocking=False, cq_id=0)
                             if mode == 2 else None, ttnn.record_event(dev, 0)))
                if len(pend) > 2:
                    ttnn.event_synchronize(pend.pop(0)[1])
        ttnn.synchronize_device(dev)
        us = (time.perf_counter() - t0) / N * 1e6
        after = logs()
        res["cases"][name] = dict(before_counts=before["h"][4:6].tolist(), **after, us=us, n=N, mode=mode)
        if wl:
            wl_ = ttnn.to_torch(wlog).to(torch.int64).reshape(R.n, LOGW) & 0xffffffff
            c = int(wl_[0, 0])
            res["cases"][name]["w_start"] = wl_[:, 2:2 + 2 * c:2].numpy()   # [core, program] kernel start ticks
            res["cases"][name]["w_end"] = wl_[:, 3:3 + 2 * c:2].numpy()
        print(f"CASE {name}: {us:.2f} us per replay (host wall), counts {before['h'][4:6].tolist()} -> {after['h'][4:6].tolist()}",
              flush=True)

    # 2. synthetic traces
    def prog(uniq=True):
        kd = []
        for k in ("cmp", "dm0", "dm1"):
            n = 3 if k == "cmp" else 21
            kw = dict(runtime_args=[(c, [c.x * 100 + c.y + i for i in range(n)]) for c in R.core_list]) if uniq else \
                dict(common_runtime_args=list(range(n)))
            if k == "dm0":
                kw["common_runtime_args"] = [wlog.buffer_address()] + kw.get("common_runtime_args", [])
            if k == "cmp":
                kd.append(ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/rp_cmp.cpp", core_ranges=R.cores,
                                                compile_time_args=[], named_compile_time_args=[], defines=[("VARIANT", "s")],
                                                config=CFG, **kw))
            else:
                defs = [("VARIANT", "s"), ("PROC", k[-1])] + ([("SPIN", str(SPIN)), ("STAMP", "1")] if k == "dm0" else [])
                kd.append(ttnn.KernelDescriptor(kernel_source=f"{HERE}/kernels/rp_dm.cpp", core_ranges=R.cores,
                                                compile_time_args=[], named_compile_time_args=[], defines=defs,
                                                config=DM(int(k[-1])), **kw))
        cbs = [ttnn.CBDescriptor(total_size=2048, core_ranges=R.cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)]) for i in range(10)]
        return ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs)

    for uniq in ((True, False) if SYN else ()):
        p = prog(uniq)
        fn = lambda: ttnn.generic_op([small, small], p)
        fn(); ttnn.synchronize_device(dev)
        for k in (1, 2):
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(k):
                fn()
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.synchronize_device(dev)
            for mode in ((0, 1, 2) if uniq else (0, 2)):
                case(f"syn{'' if uniq else 'C'}_k{k}_m{mode}", tid, mode, wl=True)
            ttnn.release_trace(dev, tid)

    # 3. the pipeline's token traces (as gapx.py)
    if PIPE:
        import soundfile as sf
        import enc_variants
        import sram_whisper as W
        lang = PIPE
        keep = f"/work/vocab/keep_{lang}_100.json"
        cdir = f"/work/fleurs_{lang}"
        counts = {lang: np.load(f"/work/vocab/counts_{lang}.npy")}
        enc_variants.install("fast12")
        w = W.SramWhisper(dev, lang, json.load(open(keep)), {}, lookahead=2, hot_counts=counts)
        w.drain = True
        from feat_fast import FastLogMel
        w.feat_fast = FastLogMel(w.proc.feature_extractor)
        from enc_pipe import EncPipe
        w.enc_pipe = EncPipe(w)
        meta = json.load(open(os.path.join(cdir, "meta.json")))
        for m in meta[:2]:
            a = sf.read(os.path.join(cdir, m["file"]), dtype="float32")[0]
            for _ in range(2):
                w.transcribe(a, m["file"])
        ttnn.synchronize_device(dev)
        for k, tid in ((1, w.trace), (2, w.trace2)):
            for mode in (0, 2) + ((3,) if w.poll else ()):
                w._bump()
                w._set(w.pos20, 40); w._set(w.pos1, 40); w._set(w.tok, w.prefix[-1])
                case(f"pipe_k{k}_m{mode}", tid, mode, read_t=(w.tok if k == 1 else w.hist), kk=k)
        # one utterance end to end, to see every replay and read of a real decode
        ttnn.synchronize_device(dev)
        before = logs()
        m = meta[2]
        a = sf.read(os.path.join(cdir, m["file"]), dtype="float32")[0]
        r = w.transcribe(a, m["file"])
        ttnn.synchronize_device(dev)
        after = logs()
        res["cases"]["utt"] = dict(before_counts=before["h"][4:6].tolist(), **after, n=0, mode=-1,
                                   info=str(r)[:300])
        print(f"CASE utt: counts {before['h'][4:6].tolist()} -> {after['h'][4:6].tolist()}", flush=True)
except Exception as ex:
    import traceback
    print("ERR", type(ex).__name__, str(ex)[:1500], flush=True)
    print("ERR at:", [f"{f.name}:{f.lineno}" for f in traceback.extract_tb(ex.__traceback__)][-6:], flush=True)
finally:
    torch.save(res, out_path)
    ttnn.close_mesh_device(dev)
