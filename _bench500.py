"""量一下 0.5B 参数模型在 8GB 卡上到底能不能训、多快。

    python -X utf8 _bench500.py
"""
import time

import torch

from mengmiao.model import GPT, preset_config


def bench(cfg, bs, ctx=256, steps=10, compile_model=True, ckpt=False):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = GPT(cfg).to("cuda")
    model.train()
    if ckpt:
        # 梯度检查点：用重算换显存（不存中间激活）
        from torch.utils.checkpoint import checkpoint

        orig = model.blocks

        class _CK(torch.nn.Module):
            def __init__(self, blocks):
                super().__init__()
                self.blocks = blocks

            def forward(self, x, cos, sin):
                for b in self.blocks:
                    x = checkpoint(b, x, cos, sin, use_reentrant=False)
                return x

        model.blocks = _CK(orig)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95),
                            weight_decay=0.1, fused=True)
    x = torch.randint(0, 16384, (bs, ctx), device="cuda")
    y = torch.randint(0, 16384, (bs, ctx), device="cuda")
    if compile_model:
        model = torch.compile(model)
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = time.time() - t0
    tok_s = steps * bs * ctx / dt
    mem = torch.cuda.max_memory_allocated() / 1e9
    print(f"bs={bs} ckpt={ckpt} compile={compile_model}: {tok_s:.0f} tok/s, {mem:.2f} GB")
    del model, opt, x, y
    torch.cuda.empty_cache()
    return tok_s


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = preset_config("mengmiao-500m")
    m = GPT(cfg)
    print(f"mengmiao-500m params = {m.num_params()/1e6:.1f}M  "
          f"(d_model={cfg.d_model}, n_layer={cfg.n_layer})")
    del m
    torch.cuda.empty_cache()
    for bs, ckpt in [(2, False), (1, False), (1, True)]:
        try:
            bench(cfg, bs=bs, ckpt=ckpt)
        except torch.OutOfMemoryError as exc:
            print(f"bs={bs} ckpt={ckpt}: OOM ({str(exc)[:60]})")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
