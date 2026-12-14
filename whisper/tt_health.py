"""Is the card usable? Opens the device, runs one small matmul on it and compares with the host. A few seconds.

  ./ttrun "timeout 90 python3 /work/tt_health.py"        # prints HEALTH OK, or nothing / an error
After a kernel that was killed while it hung (a deliberate deadlock in a probe on 2026-12-12), every later job hung
in its first program until `flock .device.lock tt-smi -r 0` (no sudo). Run this after any kill.
"""
import torch
import ttnn

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1600)
try:
    torch.manual_seed(0)
    a, b = torch.randn(1, 1, 64, 64), torch.randn(1, 1, 64, 64)
    put = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    o = ttnn.to_torch(ttnn.matmul(put(a), put(b))).float()
    err = float((o - a @ b).norm() / (a @ b).norm())
    print(f"HEALTH {'OK' if err < 0.02 else 'BAD'} (matmul rel.err {err:.4f})", flush=True)
finally:
    ttnn.close_mesh_device(dev)
