"""低层性能基准：同一配置下测 tok/s（优化前后对比用）。

    python -X utf8 _bench.py            # 默认 200M / ctx256 / bs4 / 20 步
    python -X utf8 _bench.py --compile  # 额外测 torch.compile
"""
import argparse
import time

import torch

from mengmiao.model import GPT, ModelConfig


def bench(cfg, steps=20, bs=4, ctx=256, compile_model=False, gqa=True):
    torch.manual_seed(0)
    device = "cuda"
    model = GPT(cfg).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    x = torch.randint(0, 16384, (bs, ctx), device=device)
    y = torch.randint(0, 16384, (bs, ctx), device=device)
    if compile_model:
        model = torch.compile(model)
    # warmup
    for _ in range(3):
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
    print(f"gqa={gqa} compile={compile_model}: {tok_s:.0f} tok/s, {mem:.2f} GB, loss={loss.item():.3f}")
    torch.cuda.reset_peak_memory_stats()
    return tok_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = ModelConfig(d_model=896, n_layer=20, n_head=16, n_kv_head=4, max_seq_len=512)
    bench(cfg, steps=args.steps)
    if args.compile:
        bench(cfg, steps=args.steps, compile_model=True)


if __name__ == "__main__":
    main()
