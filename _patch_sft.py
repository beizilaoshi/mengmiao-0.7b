import io

p = "mengmiao/sft.py"
s = io.open(p, encoding="utf-8").read()

s = s.replace(
    '    ap.add_argument("--compile", action="store_true", help="torch.compile（启动慢一分钟，训练快三成）")',
    '    ap.add_argument("--compile", action="store_true", help="torch.compile（启动慢一分钟，训练快三成）")\n'
    '    ap.add_argument("--opt8bit", action="store_true", help="8-bit AdamW（0.5B 上省 2.6GB 优化器状态）")\n'
    '    ap.add_argument("--grad-ckpt", action="store_true", help="梯度检查点（0.5B 必备）")\n'
    '    ap.add_argument("--bf16-params", action="store_true", help="参数直接 bf16（再省一半权重显存）")',
    1,
)

s = s.replace(
    "    model = GPT(cfg).to(device)\n    if args.init and os.path.exists(args.init):",
    "    model = GPT(cfg).to(device)\n"
    "    if args.bf16_params:\n"
    "        model = model.to(torch.bfloat16)\n"
    '        print("params stored as bfloat16")\n'
    "    if args.init and os.path.exists(args.init):",
    1,
)

s = s.replace(
    '    if getattr(args, "compile", False):',
    "    if args.grad_ckpt:\n"
    "        from .model import enable_grad_checkpoint\n"
    "        enable_grad_checkpoint(model)\n"
    '        print("gradient checkpointing enabled")\n'
    '    if getattr(args, "compile", False):',
    1,
)

s = s.replace(
    "    opt = torch.optim.AdamW(\n"
    '        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],\n'
    "        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,\n"
    "    )",
    '    groups = [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}]\n'
    "    if args.opt8bit:\n"
    "        import bitsandbytes as bnb\n"
    "        opt = bnb.optim.AdamW8bit(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)\n"
    '        print("optimizer: AdamW8bit")\n'
    "    else:\n"
    "        opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)",
    1,
)

s = s.replace(
    "enabled=torch.cuda.is_available()",
    'enabled=torch.cuda.is_available() and not getattr(args, "bf16_params", False)',
)

io.open(p, "w", encoding="utf-8").write(s)
print("sft.py patched")
