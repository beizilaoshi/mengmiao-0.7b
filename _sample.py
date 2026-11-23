# I love 梦喵
import sys
import torch
from tokenizers import Tokenizer

from mengmiao.model import GPT, preset_config
from mengmiao.chat import build_prompt
from mengmiao.data import special_ids
from mengmiao.persona import PERSONA_SYSTEM

ck = sys.argv[1]
preset = sys.argv[2] if len(sys.argv) > 2 else "mengmiao-100m"
cfg = preset_config(preset)
model = GPT(cfg)
sd = torch.load(ck, map_location="cpu")
model.load_state_dict(sd["model"] if "model" in sd else sd)
model.eval()
tok = Tokenizer.from_file("data/tokenizer/char16k.json")
sid = special_ids(tok)

prompts = ["在吗", "我今天什么都没干。", "爱是什么", "我想偷懒", "你会撒谎吗",
           "我好累", "你喜欢我吗", "我没事", "陪我待一会儿"]
if "--extra" in sys.argv:
    prompts = ["雅典娜是谁", "天为什么是蓝的", "地球到月亮有多远", "我今天很丧", "你会陪我吗"]
for p in prompts:
    ids = build_prompt(tok, sid, [("user", p)], PERSONA_SYSTEM)
    with torch.no_grad():
        out_ids = model.generate_idx(
            torch.tensor([ids]), max_new_tokens=120, temperature=0.8, top_p=0.9,
            repetition_penalty=1.15, eos_id=sid["<|eos|>"],
        )
    text = tok.decode(out_ids[0, len(ids):].tolist(), skip_special_tokens=True)
    print(f"你> {p}\n梦喵> {text.strip()}\n")
