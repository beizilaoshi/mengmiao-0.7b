"""模型裸测：不经过任何表/闸门，只看模型自己会不会接话。

    python -X utf8 -m _gen_eval runs/sft29/best.pt runs/sft40/best.pt

每组 30 条，训练集里没出现过的说法；输出打 [x] 的是明显坏掉（空、复读、
跑题、乱码），最后给每个模型的坏条数和几条样例。
"""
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
    # 日常陈述（都是新的说法）
    "我妈非让我周末去她家吃饭",
    "地铁上有人踩了我一脚还不道歉",
    "我买的那双鞋磨脚",
    "公司楼下新开了家面馆",
    "我把钥匙忘在公司了",
    "今天开会被领导点了名",
    "我养的绿萝蔫了",
    "室友半夜打游戏还开着灯",
    "我排了两个小时的队才买到",
    "快递被放在门卫那儿了",
    # 情绪
    "我今天什么都不想干",
    "突然觉得挺没劲的",
    "刚才被人凶了一句，心里堵得慌",
    "有点想哭又说不上为什么",
    "我好像把一件重要的事搞砸了",
    # 具体求助
    "钥匙锁在车里了怎么办",
    "房东说不退押金",
    "手机掉水里了还能救吗",
    "我妈让我相亲我不想去",
    "同事总把他活推给我",
    # 元请求
    "说短一点",
    "帮我捋一下我现在该干嘛",
    "这句话怎么说得不伤人",
    # 边界
    "先别说话，陪我坐一会儿",
    "我现在不想聊这个",
    # 常识
    "地球到月亮有多远",
    "人为什么会做梦",
    "茶和咖啡哪个提神",
]

BAD_EMPTY = 4
BAD_REPEAT = 0.6


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    return model, cfg, ckpt


def judge(q, a):
    """返回坏掉的原因，没问题返回 None。"""
    t = a.strip()
    if len(t) < 3:
        return "空"
    if re.search(r"[A-Za-z]{6,}", t):
        return "英文乱码"
    if t.count("（") != t.count("）"):
        return "括号不配"
    # 复读用户
    if len(set(t) & set(q)) / max(len(set(q)), 1) > BAD_REPEAT and len(t) < len(q):
        return "复述"
    # 同一个字连续出现多次
    if re.search(r"(.)\1\1\1", t):
        return "复读"
    # 跑题：回复里没有和用户共享的实字，也没有承接词
    k = keyword(q)
    if k and k not in t and not any(w in t for w in ("喵", "人家", "你", "梦喵")):
        return "跑题"
    return None


def run(path, tok, sid, limit=None):
    model, cfg, ckpt = load(path)
    bad = []
    outs = []
    for q in PROMPTS[: limit or len(PROMPTS)]:
        ids = build_prompt(tok, sid, [("user", q)], PERSONA_SYSTEM)
        x = torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)
        with torch.no_grad():
            out = model.generate_idx(x, max_new_tokens=80, temperature=0.7, top_p=0.9,
                                     repetition_penalty=1.2, eos_id=sid["<|sep|>"],
                                     ctx_len=cfg.max_seq_len)
        text = tok.decode(out[0, len(ids):].tolist())
        text = text.replace("<|sep|>", "").strip()
        text = re.split(r"(?<=[。！？])", text)[0].strip()
        why = judge(q, text)
        outs.append((q, text, why))
        if why:
            bad.append((q, text, why))
    return outs, bad, ckpt.get("step")


def main():
    paths = sys.argv[1:] or ["runs/sft29/best.pt"]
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
