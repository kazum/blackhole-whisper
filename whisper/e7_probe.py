"""e7 probe (step 1): what sets the attention program's end? The attention program (enc_sdpa.SdpaK, with the weight
prefetch kernels as in the encoder) timed per call in a trace, with the busy cores doing fewer (head, row) jobs than
they should (kernels/e7_esd_probe.cpp: runtime arg njobs; the output is wrong then, timing only).
  cd /tt && python3 /work/e7_probe.py
Operands are uninitialised L1 (timing of the matmuls / exp does not depend on the values).
Runs with ENC_E7=off, set below before enc_sdpa reads it: the probe kernel replaces only the compute kernel of the
100-core program, and has no cb_done signal for jobs moved to helpers, which "full" / "last" wait for.
What the "floor" (0 or 1 jobs on the busy cores) measures: launch + the program's prefetch kernels as this probe runs
them, not the production prefetch. The probe queues the same weight prefetch (same PRE, same wgf) call after call
without fc1's program, which consumes the prefetched group and clears its tags, in between (e7_run.py inserts a
clearing program, efc1_init.cpp, before every call for that reason). From the second call on the prefetch can find
its own tags of the call before and count as complete at once, so the floor may lack the fetch time of the real
encoder. The slope (us per job) comes from the compute-bound points and does not depend on it."""
import os, sys, time
os.environ["ENC_E7"] = "off"                           # before enc_sdpa is imported (it reads ENC_E7 at import)
import numpy as np
import ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enc_sdpa, enc_qkv, enc_fc1
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

HERE = os.path.dirname(os.path.abspath(__file__))
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=8192, trace_region_size=F.WHISPER_TRACE_REGION_SIZE)


class Probe(enc_sdpa.SdpaK):
    nj = None                                          # cy -> jobs

    def program(self, q, ka, va, p, out, pf=None):
        pd = super().program(q, ka, va, p, out, pf)
        k0 = pd.kernels[0]
        k0.kernel_source = f"{HERE}/kernels/e7_esd_probe.cpp"
        k0.runtime_args = [(c, [self.m_rows[c.y], self.nj(c.y)]) for c in self.r.core_list]
        pd.kernels = [k0] + list(pd.kernels[1:])
        return pd


def trace_us(fn, reps=(10, 40), iters=15):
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
    KS = enc_qkv.QkvS(dev)
    q, ka, va = (ttnn.allocate_tensor_on_device(s, dev) for s in (KS.q_spec, KS.ka_spec, KS.va_spec))
    K1 = enc_fc1.Fc1K(dev)
    K1.begin()
    PRE = enc_fc1.Pre(dev)
    PRE.begin()
    wgf = ttnn.allocate_tensor_on_device(K1.wg_spec, dev)
    pf = (PRE, wgf, K1.tg.buffer_address(), enc_fc1.T_W, enc_fc1.T_ONE)
    SD = Probe(dev)
    mc = ttnn.create_sharded_memory_config((enc_fc1.M_MAX * 32, 4 * 32), core_grid=ttnn.CoreGrid(y=10, x=10),
                                           strategy=ttnn.ShardStrategy.BLOCK, orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                           use_height_and_width_as_shard_shape=True)

    def run(nj_busy, nj_last, with_pf, reps=3):
        SD.nj = lambda cy: nj_last if cy == 9 else nj_busy
        f = lambda: ttnn.deallocate(SD(q, ka, va, mc, pf=pf if with_pf else None))
        return [trace_us(f) for _ in range(reps)]

    cases = [(10, 4, True), (9, 4, True), (10, 4, False), (9, 4, False), (8, 4, True), (6, 4, True), (10, 0, True),
             (1, 1, True), (0, 0, True), (10, 4, True), (9, 4, True)]
    for c in cases:
        v = run(*c)
        print(f"RES busy {c[0]:2d} jobs, last core {c[1]} jobs, prefetch {'on ' if c[2] else 'off'}: us per call "
              + " ".join(f"{x:.2f}" for x in v) + f"  (median {np.median(v):.2f})", flush=True)
except Exception:
    import traceback
    traceback.print_exc()
ttnn.close_mesh_device(dev)
