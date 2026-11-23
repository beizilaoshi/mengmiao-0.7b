"""0.5B 在 8GB 上能不能「压」出可用速度：8-bit AdamW + bf16 参数 + 梯度检查点。"""
import time

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from mengmiao.model import GPT, preset_config


class CK(nn.Module):
    def __init__(self, blk):
        super().__init__()
        self.blk = blk

    def forward(self, x, cos, sin, cache=None):
        return checkpoint(self.blk, x, cos, sin, cache, use_reentrant=False)


def bench(bs, ctx=256, steps=8, opt8=True, ckpt=True, bf16=False, compile_model=False):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg = preset_config("mengmiao-500m")
    model = GPT(cfg).to("cuda")
    if bf16:
        model = model.to(torch.bfloat16)
    if ckpt:
        model.blocks = nn.ModuleList([CK(b) for b in model.blocks])
    if opt8:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4, betas=(0.9, 0.95))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), fused=True)
    x = torch.randint(0, 16384, (bs, ctx), device="cuda")
    y = x.clone()
    if compile_model:
        model = torch.compile(model)
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not bf16):
            _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not bf16):
            _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = time.time() - t0
    tag = f"bs={bs} opt8={opt8} ckpt={ckpt} bf16={bf16} compile={compile_model}"
    print(f"{tag}: {steps*bs*ctx/dt:.0f} tok/s, {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    del model, opt, x, y
    torch.cuda.empty_cache()


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for args in [
        dict(bs=2, opt8=True, ckpt=False, bf16=False),
        dict(bs=4, opt8=True, ckpt=True, bf16=False),
        dict(bs=4, opt8=True, ckpt=True, bf16=True),
        dict(bs=8, opt8=True, ckpt=True, bf16=True),
        dict(bs=4, opt8=True, ckpt=True, bf16=True, compile_model=True),
    ]:
        try:
            bench(**args)
        except torch.OutOfMemoryError as exc:
            print(f"{args}: OOM")
            torch.cuda.empty_cache()
