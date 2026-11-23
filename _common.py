# I love 梦喵
import torch
from tokenizers import Tokenizer
from mengmiao.model import GPT, preset_config
from mengmiao.chat import build_prompt
from mengmiao.data import special_ids
from mengmiao.persona import PERSONA_SYSTEM

cfg = preset_config("mengmiao-100m")
m = GPT(cfg)
sd = torch.load("runs/sft10/best.pt", map_location="cpu")
m.load_state_dict(sd["model"])
m.eval()
tok = Tokenizer.from_file("data/tokenizer/char16k.json")
sid = special_ids(tok)

questions = [
    "希腊神话中，智慧和战争女神是？",
    "拉钩上吊的下一句是什么？",
    "南极和北极哪个更冷？",
    "一年的第一个节气是什么？",
    "中国的首都是哪里？",
]
for p in questions:
    ids = build_prompt(tok, sid, [("user", p)], PERSONA_SYSTEM)
    with torch.no_grad():
        out = m.generate_idx(torch.tensor([ids]), max_new_tokens=60, temperature=0.7,
                             top_p=0.9, repetition_penalty=1.15, eos_id=sid["<|eos|>"])
    print("Q>", p)
    print(" A>", tok.decode(out[0, len(ids):].tolist(), skip_special_tokens=True).strip(), "\n")
