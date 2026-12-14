import time, numpy as np, torch, ttnn
x = torch.randn(1,1,80,3000)
def tm(f, n=50):
    ts=[]
    for _ in range(n):
        t0=time.perf_counter(); f(); ts.append(time.perf_counter()-t0)
    return np.median(ts)*1e3
print("from_torch f32->bf16 TILE host %.3f ms" % tm(lambda: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)))
xb = x.to(torch.bfloat16)
print("torch .to(bf16) %.3f ms" % tm(lambda: x.to(torch.bfloat16)))
print("from_torch bf16 TILE host %.3f ms" % tm(lambda: ttnn.from_torch(xb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)))
print("from_torch bf16 ROW_MAJOR host %.3f ms" % tm(lambda: ttnn.from_torch(xb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)))
a = ttnn.to_torch(ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT))
b = ttnn.to_torch(ttnn.from_torch(xb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT))
print("ttnn f32->bf16 == torch RNE:", torch.equal(a, b), (a.float()-b.float()).abs().max())
