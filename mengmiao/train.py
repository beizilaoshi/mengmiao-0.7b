"""预训练循环：bf16 + 梯度累积 + cosine 学习率 + 断点续训 + 随时暂停。

暂停方式（任选其一）:
  1. 在工作区根目录新建空文件 PAUSE           -> 下次检查点时保存并退出
  2. Ctrl+C                                    -> 捕获后保存 checkpoint 再退出
恢复: 加 --resume
"""
import argparse
import json
import math
import os
import signal
import time

import torch
import torch.nn.functional as F

from .data import TokenStream
from .model import GPT, preset_config


def get_lr(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    if step > args.max_steps:
        return args.min_lr
    ratio = (step - args.warmup) / max(1, args.max_steps - args.warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return args.min_lr + coeff * (args.lr - args.min_lr)


@torch.no_grad()
def estimate_loss(model, stream, args, iters=20):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = stream.sample(args.batch_size)
        x, y = x.to(args.device), y.to(args.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(args.dtype == "bf16") and not getattr(args, "bf16_params", False)):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def save_ckpt(path, model, opt, step, args, best_val=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(
        {
            "model": {k: v.to(torch.bfloat16) for k, v in getattr(model, "_orig_mod", model).state_dict().items()},
            "optimizer": opt.state_dict(),
            "step": step,
            "config": getattr(model, "_orig_mod", model).cfg.__dict__,
            "args": vars(args),
            "best_val": best_val,
        },
        tmp,
    )
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="mengmiao-100m")
    ap.add_argument("--data", default="data/pretrain/train.bin")
    ap.add_argument("--val-data", default="data/pretrain/valid.bin")
    ap.add_argument("--out-dir", default="runs/pretrain")
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=7200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=400)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init", default=None, help="只加载权重、重新开始学习率调度")
    ap.add_argument("--slice-len", type=int, default=None,
                    help="语料是切片化的（mengmiao.slices 产物）时传切片长度，窗口会对齐到片边界")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--compile", action="store_true", help="torch.compile（启动慢一分钟，训练快三成）")
    ap.add_argument("--opt8bit", action="store_true", help="8-bit AdamW（0.5B 上把优化器状态从 3.5GB 压到 0.9GB）")
    ap.add_argument("--grad-ckpt", action="store_true", help="梯度检查点（用重算换显存，0.5B 必备）")
    ap.add_argument("--bf16-params", action="store_true", help="参数直接用 bf16（再省一半权重显存，稍不稳）")
    args = ap.parse_args()

    cfg = preset_config(args.preset)
    if args.ctx:
        cfg.max_seq_len = args.ctx
    # 96M 默认用 bf16；显存紧张时自动按 batch 调整由用户控制
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.device = str(device)

    stream = TokenStream(args.data, cfg.max_seq_len, seed=args.seed, align=args.slice_len)
    val_stream = TokenStream(args.val_data, cfg.max_seq_len, seed=args.seed + 1)
    print(f"train tokens: {len(stream.data)/1e6:.1f}M  ctx={cfg.max_seq_len}  slice={args.slice_len}")

    model = GPT(cfg).to(device)
    print(f"model: {model.num_params()/1e6:.1f}M params, preset={args.preset}")
    if args.bf16_params:
        model = model.to(torch.bfloat16)
        print("params stored as bfloat16")

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": args.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    if args.opt8bit:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(groups, lr=args.lr, betas=(args.beta1, args.beta2), eps=1e-8)
        print("optimizer: AdamW8bit")
    else:
        # fused AdamW 是单 kernel 的实现，40 系卡上比默认实现少一层 Python 开销
        try:
            opt = torch.optim.AdamW(
                groups, lr=args.lr, betas=(args.beta1, args.beta2), eps=1e-8, fused=True,
            )
        except (TypeError, RuntimeError):
            opt = torch.optim.AdamW(
                groups, lr=args.lr, betas=(args.beta1, args.beta2), eps=1e-8,
            )

    start_step = 0
    best_val = None
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
        opt.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        best_val = ckpt.get("best_val")
        print(f"resumed from {args.resume} at step {start_step}")
    elif args.init and os.path.exists(args.init):
        # 只借权重，不继承 step/lr：给「再喂一批新数据」用，学习率重新从高位退火
        ckpt = torch.load(args.init, map_location="cpu")
        model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
        print(f"initialized weights from {args.init} (fresh schedule, step 0)")

    # 梯度检查点也要放在载入权重之后：包一层 wrapper 不影响 state_dict 键名，但保持顺序一致更省心
    if args.grad_ckpt:
        from .model import enable_grad_checkpoint
        enable_grad_checkpoint(model)
        print("gradient checkpointing enabled")
    if getattr(args, "compile", False):
        try:
            import torch._dynamo as _dynamo
            _dynamo.config.suppress_errors = True
            model = torch.compile(model)
            print("torch.compile enabled")
        except Exception as exc:  # noqa: BLE001
            print(f"torch.compile unavailable: {exc}")

    tokens_per_step = args.batch_size * cfg.max_seq_len * args.grad_accum
    print(f"tokens/step = {tokens_per_step/1e3:.0f}K ; total planned = {tokens_per_step*args.max_steps/1e9:.2f}B")

    os.makedirs(args.out_dir, exist_ok=True)
    # 恢复训练时不要覆盖 args.json：恢复命令可能只带了一部分参数，覆盖会让监控面板以后还原错
    if not (args.resume and os.path.exists(os.path.join(args.out_dir, "args.json"))):
        with open(os.path.join(args.out_dir, "args.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args), f, ensure_ascii=False, indent=2)

    # 实时监控用的指标流（monitor.py 读取）
    metrics_f = open(os.path.join(args.out_dir, "metrics.jsonl"), "a", encoding="utf-8")

    def _log_metric(**kw):
        kw["t"] = time.time()
        metrics_f.write(json.dumps(kw, ensure_ascii=False) + "\n")
        metrics_f.flush()
        try:
            os.fsync(metrics_f.fileno())
        except OSError:
            pass

    _log_metric(kind="start", step=start_step, max_steps=args.max_steps,
                tokens_per_step=tokens_per_step, data_tokens=len(stream.data),
                params=model.num_params())

    stop_requested = {"v": False}

    def _sigint(signum, frame):
        print("\n[Ctrl+C] 收到中断，保存 checkpoint 后退出 ...", flush=True)
        stop_requested["v"] = True

    signal.signal(signal.SIGINT, _sigint)

    model.train()
    t0 = time.time()
    step = start_step
    paused = False
    while step < args.max_steps:
        lr = get_lr(step, args)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            x, y = stream.sample(args.batch_size)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(args.dtype == "bf16") and not getattr(args, "bf16_params", False)):
                _, loss = model(x, y)
                loss = loss / args.grad_accum
            loss.backward()
            loss_acc += loss.item()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        step += 1

        if step % args.log_every == 0:
            dt = time.time() - t0
            tok_s = tokens_per_step * args.log_every / max(dt, 1e-6)
            print(f"step {step}/{args.max_steps} | loss {loss_acc:.4f} | lr {lr:.2e} | "
                  f"{tok_s/1e3:.1f}K tok/s | elapsed {dt/60:.1f}min", flush=True)
            _log_metric(kind="log", step=step, loss=loss_acc, lr=lr,
                        tok_s=tok_s, elapsed=dt, tokens_step=tokens_per_step)
            t0 = time.time()

        if step % args.eval_every == 0:
            vl = estimate_loss(model, val_stream, args)
            print(f"  >> val loss {vl:.4f} (ppl {math.exp(vl):.1f})", flush=True)
            _log_metric(kind="eval", step=step, val_loss=vl, ppl=math.exp(vl))
            if best_val is None or vl < best_val:
                best_val = vl
                save_ckpt(os.path.join(args.out_dir, "best.pt"), model, opt, step, args, best_val)

        if step % args.save_every == 0:
            save_ckpt(os.path.join(args.out_dir, "last.pt"), model, opt, step, args, best_val)

        if stop_requested["v"] or os.path.exists("PAUSE"):
            save_ckpt(os.path.join(args.out_dir, "last.pt"), model, opt, step, args, best_val)
            _log_metric(kind="status", step=step, status="paused")
            print(f"paused & saved at step {step} -> {args.out_dir}/last.pt")
            paused = True
            break

    save_ckpt(os.path.join(args.out_dir, "last.pt"), model, opt, step, args, best_val)
    _log_metric(kind="status", step=step, status="paused" if paused else "done")
    metrics_f.close()
    print("done." if not paused else "paused. 用 --resume runs/pretrain/last.pt 继续。")


if __name__ == "__main__":
    main()
