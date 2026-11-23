"""测「胡言乱语率」：同一批题、同一解码参数，比两个 ckpt 的原始生成有多少被判为噪声。

不经过表格命中/兜底，只看模型自己说的话。
用法：python -m mengmiao.gib runs/sft26/best.pt runs/sft27/best.pt
"""
import argparse
import json
import random
import sys

import torch

from .chat import build_prompt
from .data import special_ids
from .tokenizer import load_tokenizer
from .model import GPT, ModelConfig
from .persona import PERSONA_SYSTEM
from .webchat import _looks_bad

PROMPTS = [
    "今天下班路上闻到桂花味了",
    "我把闹钟关了又睡了半小时",
    "我妈给我寄了一箱橘子",
    "楼下小卖部关门了",
    "我同学结婚请我去当伴郎",
    "今天食堂的菜太咸了",
    "我把杯子打碎了",
    "早上地铁坐反了方向",
    "我昨天梦见自己会飞",
    "冰箱里只剩一个鸡蛋",
    "我养的多肉长新叶子了",
    "今天风好大，伞都吹翻了",
    "我在想要不要报个游泳班",
    "同事借我的笔一直没还",
    "今天开会开了三个小时",
    "我想换个发型但怕剪坏",
    "手机膜摔裂了一道缝",
    "我今天走了两万步",
    "阳台上的衣服被雨淋了",
    "我好像有点上火了",
    "你觉得我该不该养只猫",
    "我今天一个人吃了火锅",
    "我买的新鞋磨脚",
    "楼下新开了一家面包店",
    "我把钥匙落在办公室了",
    "今天太阳特别好",
    "我在等一个很重要的回复",
    "我妈让我周末回家吃饭",
    "我今天什么都没做成",
    "我最近老是忘事",
    "我朋友说我不太会聊天",
    "我想给自己买个礼物",
    "今天电梯坏了我爬了十二楼",
    "我讨厌下雨天出门",
    "我把手机调成静音了",
    "我今天穿错袜子了",
    "我在想要不要剪短发",
    "我昨天熬夜看完了那部剧",
    "今天路上看到一只很胖的猫",
    "我有点想家了",
]


def load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ck["config"]) if isinstance(ck["config"], dict) else ck["config"]
    model = GPT(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, cfg


def run(path, tok, sid, device="cuda"):
    model, cfg = load(path, device)
    bad, out = 0, []
    for q in PROMPTS:
        ids = build_prompt(tok, sid, [("user", q)], PERSONA_SYSTEM)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            o = model.generate_idx(x, max_new_tokens=80, temperature=0.7, top_p=0.9,
                                   repetition_penalty=1.2, eos_id=sid["<|eos|>"],
                                   ctx_len=cfg.max_seq_len, no_repeat_ngram=3)
        text = tok.decode(o[0][len(ids):].tolist()).replace("<|eos|>", "").strip()
        is_bad = _looks_bad(text)
        bad += 1 if is_bad else 0
        out.append((q, text, is_bad))
    return bad, len(PROMPTS), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--show", type=int, default=6)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer("data/tokenizer/char16k.json")
    sid = special_ids(tok)
    for path in args.ckpts:
        bad, n, rows = run(path, tok, sid, device)
        print(f"\n== {path}  噪声 {bad}/{n} = {bad / n:.0%}")
        for q, text, is_bad in rows[: args.show]:
            mark = "X" if is_bad else "o"
            print(f"  [{mark}] {q}\n      -> {text[:70]}")


if __name__ == "__main__":
    main()
