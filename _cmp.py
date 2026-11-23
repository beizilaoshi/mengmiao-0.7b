"""同一批 prompt，两个 ckpt 各生成一遍，并排看（不经过任何表）。"""
import sys

import torch

from mengmiao.model import GPT, ModelConfig
from mengmiao.tokenizer import load_tokenizer

PROMPTS = [
    "我今天把咖啡洒键盘上了",
    "楼下新开了家面馆，人特别多",
    "他三天没回我消息了",
    "我妈非让我周末去她家吃饭",
    "我把闹钟关了又睡了半小时",
    "她说我不结婚就是不孝",
    "这个月工资又花光了",
    "我最近总是睡不好",
    "同事抢了我的功劳",
    "我想养一只狗",
]

TOK = load_tokenizer("data/tokenizer/char16k.json")


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    m = GPT(cfg)
    m.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    m.eval()
    return m.cuda(), ckpt.get("step")


def gen(model, q, n=80):
    system = "你是筑梦喵，杯艺萱的女儿，筑梦社的吉祥物。说话温柔，句尾常带「喵」，自称「梦喵」或「人家」。"
    text = f"<|system|>{system}\n<|user|>{q}\n<|assistant|>"
    ids = TOK.encode(text, add_special_tokens=False).ids
    idx = torch.tensor([ids], device="cuda")
    out = model.generate_idx(idx, max_new_tokens=n, temperature=0.7, top_p=0.9,
                             repetition_penalty=1.2, no_repeat_ngram=3)
    return TOK.decode(out[0, len(ids):].tolist())


def main():
    paths = sys.argv[1:] or ["runs/sft42/best.pt", "runs/sft45/best.pt"]
    names = [p.split("/")[1] for p in paths]
    lines = []
    for p, name in zip(paths, names):
        model, step = load(p)
        print(f"\n##### {name} (step {step})")
        for q in PROMPTS:
            a = gen(model, q)
            lines.append((q, name, a.replace("\n", " ")))
        del model
        torch.cuda.empty_cache()
    print("\n\n===== 并排 =====")
    by_q = {}
    for q, name, a in lines:
        by_q.setdefault(q, {})[name] = a
    for q, d in by_q.items():
        print("\nQ:", q)
        for name in names:
            print(f"  [{name}] {d.get(name,'')}")


if __name__ == "__main__":
    main()
