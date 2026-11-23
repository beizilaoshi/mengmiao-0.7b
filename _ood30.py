"""30 条全新 OOD 题的同一套考卷：sft10 / sft19 / sft20 对比。"""
import gc
import re

import torch

from mengmiao.data import special_ids
from mengmiao.model import GPT, ModelConfig
from mengmiao.persona import PERSONA_SYSTEM
from mengmiao.tokenizer import load_tokenizer
from mengmiao.chat import build_prompt

CASES = [
    "他三天没回我消息了", "室友半夜打游戏吵得我睡不着", "我妈又催我相亲了",
    "老板让我周末加班", "我家猫吐了", "钥匙锁车里了", "外卖洒了一地",
    "面试被放鸽子了", "侄子发烧了", "股票跌了一半", "跟同事闹别扭了",
    "半夜三点醒了睡不着", "手机没电了找不着充电器", "房东说要涨房租",
    "食堂吃到头发", "打完球腿酸得要命", "电脑蓝屏了做的东西没了",
    "耳机只剩一边有声", "楼下狗追我", "表弟考上大学了", "我妈让我回家过年",
    "养了三年的鱼死了", "我好像胖了十斤", "牙疼了好几天",
    "洗衣机坏了衣服泡一天", "公交卡丢了", "加班到十一点才到家",
    "想辞职又不敢", "我爸住院了", "今天什么都没有干",
]

STOP = set("的了是在我不你们他她它这那个吗呢吧啊呀哦嗯哈就都也和与很太真好吃要会能想过被把给让对从")


def bigrams(text):
    chars = re.sub(r"[^\u4e00-\u9fff]", "", text)
    return {chars[i:i + 2] for i in range(len(chars) - 1)}


def shared(user, reply):
    ub = bigrams(user) - STOP
    rb = bigrams(reply)
    return len(ub & rb) >= 1


def load(ckpt):
    ck = torch.load(ckpt, map_location="cuda", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    model = GPT(cfg).to("cuda")
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, ck


def run(ckpt, tok, sid):
    model, cfg, ck = load(ckpt)
    out = []
    with torch.no_grad():
        for q in CASES:
            ids = build_prompt(tok, sid, [("user", q)], PERSONA_SYSTEM)
            idx = torch.tensor([ids], dtype=torch.long, device="cuda")
            gen = model.generate_idx(idx, max_new_tokens=72, temperature=0.75, top_p=0.9,
                                     repetition_penalty=1.2, eos_id=sid["<|eos|>"],
                                     ctx_len=cfg.max_seq_len, no_repeat_ngram=3)
            text = tok.decode(gen[0].tolist()[len(ids):]).strip()
            out.append((q, text))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return ck.get("step"), ck.get("best_val"), out


def main():
    tok = load_tokenizer("data/tokenizer/char16k.json")
    sid = special_ids(tok)
    results = {}
    import sys
    pairs = [("sft21", "runs/sft21/best.pt"), ("sft22", "runs/sft22/best.pt")]
    if len(sys.argv) > 2:
        pairs = [(sys.argv[i], sys.argv[i + 1]) for i in range(1, len(sys.argv) - 1, 2)]
    for name, path in pairs:
        step, val, out = run(path, tok, sid)
        good = sum(1 for q, r in out if shared(q, r))
        echo = sum(1 for q, r in out if "你说的「" in r)
        results[name] = (step, val, good, echo, out)
        print(f"{name}: step={step} val={val} 接住={good}/30 回声={echo}/30")

    print("\n逐题：")
    for i, q in enumerate(CASES):
        print(f"\n【{q}】")
        for name in results:
            print(f"  {name}: {results[name][4][i][1][:70]}")


if __name__ == "__main__":
    main()
