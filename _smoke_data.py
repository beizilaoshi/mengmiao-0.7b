"""给 compile 冒烟测试造一份小切片数据（随机 token，只验证流程）。"""
import numpy as np

rng = np.random.default_rng(0)
n_slices = 2000
data = rng.integers(0, 16384, size=(n_slices, 256), dtype=np.uint16)
with open("data/_smoke/slice256.bin", "wb") as fh:
    data.tofile(fh)
data2 = rng.integers(0, 16384, size=(200, 256), dtype=np.uint16)
with open("data/_smoke/valid256.bin", "wb") as fh:
    data2.tofile(fh)
print("smoke data ready", n_slices * 256, "tokens")
