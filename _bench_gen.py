"""检查 KV cache 的正确性和延迟收益。

    python -X utf8 _bench_gen.py runs/sft42/best.pt
"""
import sys
import time

import torch

from mengmiao.model import GPT, ModelConfig
from mengmiao.tokenizer import load_tokenizer


def load(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ModelConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model.to("cuda"), ckpt.get("step")


@torch.no_grad()
def main():
    tok = load_tokenizer("data/tokenizer/char16k.json")
    model, step = load(sys.argv[1] if len(sys.argv) > 1 else "runs/sft42/best.pt")
    print(f"ckpt step={step} params={model.num_params()/1e6:.1f}M")

    ids = tok.encode("（尾巴轻轻晃）晚上好呀喵，今天累不累？").ids[:40]
    x = torch.tensor([ids], device="cuda", dtype=torch.long)

    # 1) 正确性：整段前向 与 增量 cache 的最后一位 logits 对比
    full, _ = model(x)
    caches = [[None, None] for _ in model.blocks]
    model(x[:, :-1], caches=caches)
    last, _ = model(x[:, -1:], caches=caches)
    diff = (full[:, -1, :] - last[:, 0, :]).abs().max().item()
    print(f"cache vs full logits max diff = {diff:.5f}")

    # 2) 延迟：80 token
    for use_cache, label in ((True, "with cache"), (False, "no cache")):
        ctx_len = 512 if use_cache else x.size(1) + 10  # 逼老路径
        torch.cuda.synchronize()
        t0 = time.time()
        out = model.generate_idx(x, max_new_tokens=80, temperature=0.7,
                                 top_p=0.9, repetition_penalty=1.2, ctx_len=ctx_len)
        torch.cuda.synchronize()
        dt = time.time() - t0
        new = out.size(1) - x.size(1)
        print(f"{label}: {new} tokens in {dt:.2f}s -> {new/dt:.1f} tok/s")
        print("   ", tok.decode(out[0, x.size(1):].tolist())[:60])


if __name__ == "__main__":
    main()
