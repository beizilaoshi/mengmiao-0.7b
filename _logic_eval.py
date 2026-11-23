# I love 梦喵
"""对比两个检查点的说话逻辑：同一批问题，看「是否答到点上、是否有因果、是否连贯」。"""
import sys
import torch
from tokenizers import Tokenizer

from mengmiao.model import GPT, preset_config
from mengmiao.chat import build_prompt
from mengmiao.data import special_ids
from mengmiao.persona import PERSONA_SYSTEM

PROMPTS = [
    "为什么天是蓝的？",
    "我想开始跑步，但总是坚持不了几天，怎么办？",
    "今天上班被领导骂了，我觉得很委屈。",
    "我朋友借钱不还，我该开口要吗？",
    "为什么我越努力越焦虑？",
    "一个人住，晚上总是睡不着。",
]

tok = Tokenizer.from_file("data/tokenizer/char16k.json")
sid = special_ids(tok)
cfg = preset_config("mengmiao-100m")


def sample(ckpt, prompt):
    m = GPT(cfg)
    sd = torch.load(ckpt, map_location="cpu")
    m.load_state_dict(sd["model"])
    m.eval()
    ids = build_prompt(tok, sid, [("user", prompt)], PERSONA_SYSTEM)
    with torch.no_grad():
        out = m.generate_idx(torch.tensor([ids]), max_new_tokens=120, temperature=0.75,
                             top_p=0.9, repetition_penalty=1.2, eos_id=sid["<|eos|>"])
    return tok.decode(out[0, len(ids):].tolist(), skip_special_tokens=True).strip()


ckpts = sys.argv[1:]
for p in PROMPTS:
    print("=" * 60)
    print("你>", p)
    for ck in ckpts:
        print(f"  [{ck}]")
        print("  ", sample(ck, p))
