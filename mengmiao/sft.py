"""SFT：把预训练模型调成「筑梦喵」的说话方式（人设对话 + 一部分 LCCC 通用闲聊）。"""
import argparse
import json
import os
import random
import time

import torch

from .data import SFTDataset, encode_messages, iter_dialogs, load_sft_jsonl, special_ids
from .model import GPT, preset_config
from .persona import PERSONA_SYSTEM
from .tokenizer import load_tokenizer


def lccc_to_messages(paths, max_dialogs, rng):
    out = []
    for turns in iter_dialogs(paths, max_dialogs):
        if len(turns) < 2:
            continue
        msgs = []
        for i, t in enumerate(turns):
            msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": t})
        if msgs[-1]["role"] != "assistant":
            msgs = msgs[:-1]
        if len(msgs) < 2:
            continue
        out.append(msgs)
    rng.shuffle(out)
    return out


@torch.no_grad()
def eval_loss(model, ds, args, iters=30):
    model.eval()
    rng = random.Random(0)
    total = 0.0
    for _ in range(iters):
        x, y = ds.batch(args.batch_size, rng)
        x, y = x.to(args.device), y.to(args.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available() and not getattr(args, "bf16_params", False)):
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="mengmiao-100m")
    ap.add_argument("--init", default="runs/pretrain/best.pt")
    ap.add_argument("--persona-data", default="data/persona/train.jsonl")
    ap.add_argument("--persona-valid", default="data/persona/valid.jsonl")
    ap.add_argument("--lccc-files", nargs="*", default=["data/raw/lccc_base_train.jsonl.gz"])
    ap.add_argument("--lccc-dialogs", type=int, default=12000)
    ap.add_argument("--persona-repeat", type=int, default=2)
    ap.add_argument("--out-dir", default="runs/sft")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--compile", action="store_true", help="torch.compile（启动慢一分钟，训练快三成）")
    ap.add_argument("--opt8bit", action="store_true", help="8-bit AdamW（0.5B 上省 2.6GB 优化器状态）")
    ap.add_argument("--grad-ckpt", action="store_true", help="梯度检查点（0.5B 必备）")
    ap.add_argument("--bf16-params", action="store_true", help="参数直接 bf16（再省一半权重显存）")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.device = str(device)

    tok = load_tokenizer("data/tokenizer/char16k.json")
    sid = special_ids(tok)

    cfg = preset_config(args.preset)
    model = GPT(cfg).to(device)
    if args.bf16_params:
        model = model.to(torch.bfloat16)
        print("params stored as bfloat16")
    if args.init and os.path.exists(args.init):
        ckpt = torch.load(args.init, map_location="cpu")
        model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
        print(f"init from {args.init} (step {ckpt.get('step')})")
    else:
        print("no init checkpoint, training from random init")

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

    persona = load_sft_jsonl(args.persona_data) * args.persona_repeat
    general = lccc_to_messages(args.lccc_files, args.lccc_dialogs, rng) if args.lccc_files else []
    print(f"sft examples: persona={len(persona)} general={len(general)}")

    # 人设样本带 SYSTEM；通用闲聊样本不带（避免人设被普通口吻冲淡）
    sft_examples = [(m, PERSONA_SYSTEM) for m in persona] + [(m, None) for m in general]
    rng.shuffle(sft_examples)
    ds = SFTDataset(sft_examples, tok, sid, max_len=args.max_len)
    valid = SFTDataset(load_sft_jsonl(args.persona_valid), tok, sid, PERSONA_SYSTEM, args.max_len)
    print(f"sft dataset: {len(ds)} usable / valid {len(valid)}")

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}]
    if args.opt8bit:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
        print("optimizer: AdamW8bit")
    else:
        opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    steps_per_epoch = max(1, len(ds) // args.batch_size)
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    start = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        else:
            print("checkpoint 没有 optimizer 状态，只恢复权重（优化器重新开始）")
        start = ckpt["step"]
        print(f"resumed at step {start}")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(args), "job": "sft"}, f, ensure_ascii=False, indent=2)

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

    _log_metric(kind="start", step=start, max_steps=total_steps,
                tokens_per_step=args.batch_size * args.max_len,
                data_tokens=len(ds), params=model.num_params(), job="sft")

    model.train()
    t0 = time.time()
    paused = False
    best_val = float("inf")
    for step in range(start, total_steps):
        if step < args.warmup:
            lr = args.lr * (step + 1) / args.warmup
        else:
            ratio = (step - args.warmup) / max(1, total_steps - args.warmup)
            lr = args.min_lr + 0.5 * (1 + __import__("math").cos(__import__("math").pi * ratio)) * (args.lr - args.min_lr)
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = ds.batch(args.batch_size, rng)
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available() and not getattr(args, "bf16_params", False)):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % args.log_every == 0:
            dt = time.time() - t0
            print(f"step {step+1}/{total_steps} | loss {loss.item():.4f} | lr {lr:.2e} | {dt:.0f}s/{args.log_every}step", flush=True)
            _log_metric(kind="log", step=step + 1, loss=loss.item(), lr=lr,
                        elapsed=dt, tok_s=(args.batch_size * args.max_len * args.log_every) / max(dt, 1e-6))
            t0 = time.time()

        if (step + 1) % args.eval_every == 0 or step + 1 == total_steps:
            vl = eval_loss(model, valid, args)
            print(f"  >> persona val loss {vl:.4f}", flush=True)
            _log_metric(kind="eval", step=step + 1, val_loss=vl, ppl=__import__("math").exp(vl))
            torch.save({"model": {k: v.to(torch.bfloat16) for k, v in getattr(model, "_orig_mod", model).state_dict().items()},
                        "config": cfg.__dict__, "step": step + 1}, os.path.join(args.out_dir, "last.pt"))
            if vl < best_val:
                best_val = vl
                torch.save({"model": {k: v.to(torch.bfloat16) for k, v in getattr(model, "_orig_mod", model).state_dict().items()},
                            "config": cfg.__dict__, "step": step + 1}, os.path.join(args.out_dir, "best.pt"))
            if os.path.exists("PAUSE"):
                print("PAUSE detected, stop after saving.")
                paused = True
                break

    _log_metric(kind="status", step=step + 1, status="paused" if paused else "done")
    metrics_f.close()

    torch.save({"model": {k: v.to(torch.bfloat16) for k, v in getattr(model, "_orig_mod", model).state_dict().items()},
                "config": cfg.__dict__, "step": step + 1}, os.path.join(args.out_dir, "last.pt"))
    print("sft done ->", os.path.join(args.out_dir, "last.pt"))


if __name__ == "__main__":
    main()
