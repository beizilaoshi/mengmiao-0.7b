"""核对「从零训练」的证据链：打印配置、参数量、初始化方式、语料与训练记录。

    python -X utf8 _verify_scratch.py                      # 默认看 runs/scratch700
    python -X utf8 _verify_scratch.py runs/scratch700_sft
"""
import json
import os
import sys


def read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "runs/scratch700"
    print(f"== 检查 {run} ==")

    args_path = os.path.join(run, "args.json")
    if os.path.exists(args_path):
        a = json.load(open(args_path, encoding="utf-8"))
        init = a.get("init") or a.get("resume")
        print(f"preset      : {a.get('preset')}")
        print(f"init/resume : {init!r}   <- None 表示随机初始化（从零）")
        print(f"data/val    : {a.get('data')} / {a.get('val_data')}")
        print(f"ctx/batch   : ctx={a.get('ctx')} bs={a.get('batch_size')} accum={a.get('grad_accum')}")
        print(f"lr / steps  : lr={a.get('lr')} max_steps={a.get('max_steps')}")
        print(f"precision   : opt8bit={a.get('opt8bit')} bf16_params={a.get('bf16_params')} grad_ckpt={a.get('grad_ckpt')} compile={a.get('compile')}")
    else:
        print("args.json 缺失（旧的 run 没有记录）")

    ck_path = os.path.join(run, "best.pt")
    if os.path.exists(ck_path) and os.path.getsize(ck_path) > 1e6:
        print(f"checkpoint  : {ck_path} ({os.path.getsize(ck_path)/1e9:.2f} GB)")
        try:
            import torch
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            cfg = ck.get("config") or {}
            print(f"config      : {cfg}")
            sd = ck.get("model") or {}
            n = sum(v.numel() for v in sd.values()) if sd else 0
            if n:
                print(f"params      : {n/1e6:.1f} M （含 tied 词表只算一次）")
            print(f"step        : {ck.get('step')}")
        except Exception as exc:  # noqa: BLE001
            print(f"读 checkpoint 失败: {exc}")

    mpath = os.path.join(run, "metrics.jsonl")
    rows = read_jsonl(mpath)
    evals = [r for r in rows if r.get("kind") == "eval"]
    if evals:
        best = min(evals, key=lambda r: r["val_loss"])
        print(f"evals       : {len(evals)} 次，best val {best['val_loss']:.4f} @ step {best['step']} (ppl {best.get('ppl', 0):.2f})")
        print(f"last eval   : step {evals[-1]['step']} val {evals[-1]['val_loss']:.4f}")
    starts = [r for r in rows if r.get("kind") == "log"]
    if starts:
        print(f"train log   : {len(starts)} 条，首条 step {starts[0]['step']} loss {starts[0]['loss']:.4f}")

    meta = os.path.join(os.path.dirname(args_path), "data", "slice.meta.json")
    if not os.path.exists(meta):
        meta = "data/pretrain18/slice.meta.json"
    if os.path.exists(meta):
        m = json.load(open(meta, encoding="utf-8"))
        print(f"corpus      : {meta} -> {m.get('tokens'):,} tokens, {m.get('slices'):,} slices x {m.get('slice_len')}")


if __name__ == "__main__":
    main()
