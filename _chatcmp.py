# I love 梦喵
"""陪聊向对比：同一批日常话，比较多个 ckpt 的回复是否像个人。"""
import sys

import torch
from tokenizers import Tokenizer

from mengmiao.chat import build_prompt
from mengmiao.data import special_ids
from mengmiao.model import GPT, preset_config
from mengmiao.persona import PERSONA_SYSTEM

PROMPTS = [
    "我今天好累",
    "你在干嘛呀",
    "我今天什么都没干",
    "我想偷懒",
    "我没事",
    "陪我待一会儿吧",
    "我好像喜欢上一个人了",
    "我今天做错了一件事",
    "你觉得我这个人怎么样",
    "我好矫情啊",
]


def load(ck):
    cfg = preset_config("mengmiao-100m")
    model = GPT(cfg)
    sd = torch.load(ck, map_location="cpu")
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    model.eval()
    return cfg, model


def main():
    ckpts = sys.argv[1:]
    tok = Tokenizer.from_file("data/tokenizer/char16k.json")
    sid = special_ids(tok)
    for ck in ckpts:
        cfg, model = load(ck)
        print("=" * 60)
        print("CKPT", ck)
        for p in PROMPTS:
            ids = build_prompt(tok, sid, [("user", p)], PERSONA_SYSTEM)
            with torch.no_grad():
                out = model.generate_idx(
                    torch.tensor([ids]), max_new_tokens=96, temperature=0.75, top_p=0.9,
                    repetition_penalty=1.2, eos_id=sid["<|eos|>"], ctx_len=cfg.max_seq_len,
                    no_repeat_ngram=3,
                )
            text = tok.decode(out[0, len(ids):].tolist(), skip_special_tokens=True).strip()
            cut = min([text.find(c) for c in "。！？!?" if text.find(c) > 3] or [len(text)])
            print(f"你> {p}\n   {text[:cut + 1]}")


if __name__ == "__main__":
    main()
