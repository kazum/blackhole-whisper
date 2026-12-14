"""How the L1 of rows 8-9 can be given to something else when the vocabulary table is in DRAM (no decoder needed).

python3 /work/vdram_l1_probe.py
(1) ordinary allocation: arena only on rows 0-7 (Arena(y1=7)), then a height-sharded uint8 tensor on the 20 cores of
    rows 8-9: is the L1 allocator lockstep (same address range reserved on every core)?
(2) views: arena on rows 0-9; a view on rows 8-9 extending E bytes below the arena base; does a program whose circular
    buffers reach into that range on those cores fail ("clash"), and is a later ordinary L1 allocation placed over it?
"""
import torch
import ttnn
import sram_decoder as S
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as F

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=F.WHISPER_L1_SMALL_SIZE,
                            trace_region_size=F.WHISPER_TRACE_REGION_SIZE)
ROWS89 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 8), ttnn.CoreCoord(9, 9))})
free = lambda: ttnn.get_memory_view(dev, ttnn.BufferType.L1).total_bytes_free_per_bank


def short(e):
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    msg = next((l for l in lines if "TT_FATAL" in l or "TT_THROW" in l or "Out of Memory" in l or "clash" in l), lines[0] if lines else repr(e))
    return msg[:300]


def plain(nbytes, row=2048):
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                            ttnn.ShardSpec(ROWS89, [nbytes // row, row], ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.allocate_tensor_on_device(ttnn.TensorSpec([20 * (nbytes // row), row], ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, mem), dev)


try:
    print(f"INFO free L1 per core, empty device: {free()} B", flush=True)
    a = S.Arena(dev, 1_267_712, x1=9, y1=7)
    print(f"INFO arena rows 0-7 only: base {a.base}, free per core {free()} B", flush=True)
    for mb in (0.1, 0.18, 0.8):
        n = int(mb * 1e6) // 2048 * 2048
        try:
            t = plain(n)
            print(f"RES (1) plain {n} B/core on rows 8-9 (arena on rows 0-7): allocated at {t.buffer_address()}, free per core now {free()}", flush=True)
            ttnn.deallocate(t)
        except Exception as e:  # noqa
            print(f"RES (1) plain {n} B/core on rows 8-9 (arena on rows 0-7): FAILS: {short(e)}", flush=True)
    a.release()

    arena = S.Arena(dev, 1_267_712)
    voc = S.Ring(dev, 10, 2, 0, 8, arena)
    print(f"INFO arena rows 0-9: base {arena.base}, free per core {free()} B", flush=True)
    for below in (0, 65536, 131072):
        size = arena.size + below
        spec = ttnn.TensorSpec([20 * (size // 2048), 2048], ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT,
                               voc.mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (size // 2048, 2048)))
        spans = ttnn.PerNodeMeshDeviceMemorySpan({S.COORD: ttnn.PerNodeDeviceLocalMemorySpan(
            {c: ttnn.NodeLocalSpan(arena.base - below, size) for c in voc.core_list})})
        try:
            v = ttnn.experimental_create_sram_tensor_view(dev, spec, spans)
            print(f"RES (2) view {size} B/core on rows 8-9 at {arena.base - below} ({below} B below the arena): created, "
                  f"free per core now {free()}", flush=True)
        except Exception as e:  # noqa
            print(f"RES (2) view {below} B below the arena: FAILS: {short(e)}", flush=True)
            continue
        # an ordinary L1 tensor allocated now: does it land inside the view's range?
        t = plain(16384)
        print(f"RES (2)   plain 16 KB on rows 8-9 allocated at {t.buffer_address()} (view range starts {arena.base - below})", flush=True)
        ttnn.deallocate(t)
        # matmuls on the whole grid (includes rows 8-9) with growing circular buffers
        x = ttnn.from_torch(torch.randn(1, 1, 32, 1280), dtype=S.BF16, layout=S.TILE, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        w = ttnn.from_torch(torch.randn(1, 1, 1280, 32 * 110 * 8), dtype=S.BFP8, layout=S.TILE, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for pcn, bw in ((2, 2), (4, 4), (8, 4), (8, 8)):
            pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=bw,
                                                                   out_subblock_h=1, out_subblock_w=min(pcn, 4), per_core_M=1, per_core_N=pcn,
                                                                   fuse_batch=True, fused_activation=None, mcast_in0=True)
            cb = (2 * bw * pcn * 1088 + pcn * 2048 + 2 * bw * 2048) // 1024
            try:
                o = ttnn.matmul(x, w[:, :, :, :32 * 110 * pcn] if pcn < 8 else w, program_config=pc, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=S.BF16)
                ttnn.synchronize_device(dev)
                print(f"RES (2)   matmul per_core_N {pcn} in0_block_w {bw} (~{cb} KB CBs): ran", flush=True)
                ttnn.deallocate(o)
            except Exception as e:  # noqa
                print(f"RES (2)   matmul per_core_N {pcn} in0_block_w {bw} (~{cb} KB CBs): FAILS: {short(e)} | {str(e)[:400]!r}", flush=True)
        for z in (x, w, v):
            ttnn.deallocate(z)
except Exception as e:  # noqa
    print(f"ERR {type(e).__name__}: {short(e)}", flush=True)
ttnn.close_mesh_device(dev)
