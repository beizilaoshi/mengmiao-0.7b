"""让 webchat 的 main() 支持 --qwen 分支。"""
import io

P = "mengmiao/webchat.py"
src = io.open(P, encoding="utf-8").read()
old = '''    torch.set_num_threads(args.threads)
    load_model(ckpt, pick_device(args.device), args.tokenizer)'''
new = '''    torch.set_num_threads(args.threads)
    if args.qwen:
        load_qwen(args.qwen, args.adapter, pick_device(args.device))
    else:
        load_model(ckpt, pick_device(args.device), args.tokenizer)'''
assert old in src
src = src.replace(old, new, 1)

# --qwen 时不该因为找不到自家 ckpt 退出
old2 = '''    if not ckpt or not os.path.exists(ckpt):
        raise SystemExit("找不到模型，先训练：.\\\\run.ps1 train 然后 .\\\\run.ps1 sft")'''
new2 = '''    if not args.qwen and (not ckpt or not os.path.exists(ckpt)):
        raise SystemExit("找不到模型，先训练：.\\\\run.ps1 train 然后 .\\\\run.ps1 sft")'''
assert old2 in src, "anchor2"
src = src.replace(old2, new2, 1)

io.open(P, "w", encoding="utf-8", newline="\n").write(src)
print("patched main")
