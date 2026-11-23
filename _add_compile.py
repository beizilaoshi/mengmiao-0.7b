"""给 train.py / sft.py 加 --compile（torch.compile，实测 +32% tok/s）。

    python -X utf8 _add_compile.py
"""
import io

TAIL_FLAG = '''    ap.add_argument("--seed", type=int, default=1337)'''

FLAG_LINE = '''    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--compile", action="store_true", help="torch.compile（启动慢一分钟，训练快三成）")'''

COMPILE_SNIP = '''    if getattr(args, "compile", False):
        try:
            import torch._dynamo as _dynamo
            _dynamo.config.suppress_errors = True
            model = torch.compile(model)
            print("torch.compile enabled")
        except Exception as exc:  # noqa: BLE001
            print(f"torch.compile unavailable: {exc}")'''

for path, anchor in (("mengmiao/train.py", "    print(f\"model: {model.num_params()/1e6:.1f}M params, preset={args.preset}\")"),
                     ("mengmiao/sft.py", None)):
    s = io.open(path, encoding="utf-8").read()
    if "--compile" in s:
        print(path, "already patched")
        continue
    if anchor and anchor in s:
        s = s.replace(anchor, anchor + "\n" + COMPILE_SNIP, 1)
    else:
        print(path, "anchor missing, please patch manually")
        continue
    s = s.replace(TAIL_FLAG, FLAG_LINE, 1)
    # 存盘时取原始 module（compile 包了一层 _orig_mod）
    s = s.replace('"model": {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}',
                  '"model": {k: v.to(torch.bfloat16) for k, v in getattr(model, "_orig_mod", model).state_dict().items()}')
    s = s.replace('"config": model.cfg.__dict__', '"config": getattr(model, "_orig_mod", model).cfg.__dict__')
    io.open(path, "w", encoding="utf-8").write(s)
    print(path, "patched")
