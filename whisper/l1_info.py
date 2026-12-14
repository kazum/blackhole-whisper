import ttnn
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600)
for bt in (ttnn.BufferType.L1, ttnn.BufferType.L1_SMALL, ttnn.BufferType.DRAM):
    try:
        v = ttnn.get_memory_view(dev, bt)
        print("MEM", bt, {a: getattr(v, a) for a in dir(v) if not a.startswith("_") and not callable(getattr(v, a))}, flush=True)
    except Exception as e:
        print("MEM ERR", bt, str(e)[:200])
ttnn.close_mesh_device(dev)
