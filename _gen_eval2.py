"""留出集裸测：跟 _gen_eval.py 同样的判分，但 20 条全是新说法（没进过矫正集）。

    python -X utf8 -m _gen_eval2 runs/sft42/best.pt runs/sft51/best.pt
"""
import os
import re
import sys

import torch

from mengmiao.chat import build_prompt
from mengmiao.data import special_ids
from mengmiao.model import GPT, ModelConfig
from mengmiao.persona import PERSONA_SYSTEM
from mengmiao.reflect import keyword
from mengmiao.tokenizer import load_tokenizer

PROMPTS = [
    "我早上出门忘带伞，回来淋成落汤鸡",
    "同事今天夸我方案写得好",
    "我们家楼下那只橘猫又来蹭饭了",
    "刚才跟朋友打电话，她说要结婚了",
    "我今天跑了三公里，腿有点酸",
    "老板说明天要交周报",
    "我把牛奶放冰箱忘了喝，过期了",
    "地铁上听到一首很好听的歌",
    "我妈给我寄了点腊肠",
    "同学借了我一千块钱一直不还",
    "今天太阳很好，晒被子了",
    "我试着早睡，结果又刷手机到一点",
    "楼下装修吵了一个星期",
    "我把洗衣液倒多了",
    "他约我周末看电影，我有点紧张",
    "我做的红烧肉糊了",
    "今天上班路上碰到前同事",
    "我好像感冒了，嗓子疼",
    "猫把我的耳机线咬断了",
    "今天加班到十点，打车回家",
]

BAD_REPEAT = 0.6


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    return model, cfg, ckpt


def judge(q, a):
    t = a.strip()
    if len(t) < 3:
        return "空"
    if re.search(r"[A-Za-z]{6,}", t):
        return "英文乱码"
    if t.count("（") != t.count("）"):
        return "括号不配"
    if len(set(t) & set(q)) / max(len(set(q)), 1) > BAD_REPEAT and len(t) < len(q):
        return "复述"
    if re.search(r"(.)\1\1\1", t):
        return "复读"
    k = keyword(q)
    if k and k not in t and not any(w in t for w in ("喵", "人家", "你", "梦喵")):
        return "跑题"
    return None


def run(path, tok, sid):
    model, cfg, ckpt = load(path)
    outs, bad = [], []
    for q in PROMPTS:
        ids = build_prompt(tok, sid, [("user", q)], PERSONA_SYSTEM)
        x = torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)
        with torch.no_grad():
            out = model.generate_idx(x, max_new_tokens=80,
                                     temperature=float(os.environ.get("EVAL_TEMP", 0.7)),
                                     top_p=float(os.environ.get("EVAL_TOP_P", 0.9)),
                                     repetition_penalty=float(os.environ.get("EVAL_REP", 1.2)),
                                     eos_id=sid["<|sep|>"], ctx_len=cfg.max_seq_len)
        text = tok.decode(out[0, len(ids):].tolist()).replace("<|sep|>", "").strip()
        text = re.split(r"(?<=[。！？])", text)[0].strip()
        why = judge(q, text)
        outs.append((q, text, why))
        if why:
            bad.append((q, text, why))
    return outs, bad, ckpt.get("step")


def main():
    paths = sys.argv[1:] or ["runs/sft42/best.pt"]
    tok = load_tokenizer("data/tokenizer/char16k.json")
    sid = special_ids(tok)
    for p in paths:
        outs, bad, step = run(p, tok, sid)
        print(f"\n===== {p} (step {step})  坏 {len(bad)}/{len(outs)}")
        for q, a, why in outs:
            mark = f"[x:{why}]" if why else "[o]"
            print(f"  {mark} {q}\n      -> {a}")
    print()


if __name__ == "__main__":
    main()
