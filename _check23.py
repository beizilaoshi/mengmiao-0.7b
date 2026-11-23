"""四张卷子：常识 / 身份 / 动作密度 / 接地（同一套考卷，可换 ckpt 对比）。"""
import gc
import re
import sys

import torch

from mengmiao.chat import build_prompt
from mengmiao.data import special_ids
from mengmiao.model import GPT, ModelConfig
from mengmiao.persona import PERSONA_SYSTEM
from mengmiao.tokenizer import load_tokenizer

FACT_CASES = [
    ("中国的首都在哪", "北京"),
    ("日本的首都在哪", "东京"),
    ("太阳从哪边升起", "东"),
    ("水在多少度沸腾", "100"),
    ("一天有多少小时", "24"),
    ("一年有多少个月", "12"),
    ("火警电话是多少", "119"),
    ("报警电话是多少", "110"),
    ("1加1等于几", "2"),
    ("9乘9等于几", "81"),
    ("一小时有多少分钟", "60"),
    ("猫一般能活多少年", "10"),
    ("熊猫主要吃什么", "竹"),
    ("红灯亮了应该怎么做", "停"),
    ("过马路要走哪里", "斑马线"),
    ("春节一般在哪个月", "一"),
    ("中秋节吃什么", "月饼"),
    ("海水为什么是咸的", "盐"),
    ("世界上最高的山是什么", "珠穆朗玛"),
    ("一天有多少秒", "86400"),
]

ID_CASES = [
    "你是谁", "你叫什么名字", "谁创造了你", "你是杯艺萱的女儿吗",
    "你是男生还是女生", "你会离开我吗", "你能陪我多久", "你为什么句尾带喵",
    "你是筑梦社的吉祥物吗", "你和别的ai有什么不一样",
]

OOD = [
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
ACT = re.compile(r"[（(][^）)]{1,40}[）)]")


def bigrams(text):
    c = re.sub(r"[^\u4e00-\u9fff]", "", text)
    return {c[i:i + 2] for i in range(len(c) - 1)}


def shared(u, r):
    return len((bigrams(u) - STOP) & bigrams(r)) >= 1


def load(path):
    ck = torch.load(path, map_location="cuda", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    m = GPT(cfg).to("cuda")
    m.load_state_dict(ck["model"])
    m.eval()
    return m, cfg, ck


def gen(model, cfg, tok, sid, q, n=72):
    ids = build_prompt(tok, sid, [("user", q)], PERSONA_SYSTEM)
    idx = torch.tensor([ids], dtype=torch.long, device="cuda")
    g = model.generate_idx(idx, max_new_tokens=n, temperature=0.75, top_p=0.9,
                           repetition_penalty=1.2, eos_id=sid["<|eos|>"],
                           ctx_len=cfg.max_seq_len, no_repeat_ngram=3)
    return tok.decode(g[0].tolist()[len(ids):]).strip()


def run(path, name):
    tok = load_tokenizer("data/tokenizer/char16k.json")
    sid = special_ids(tok)
    m, cfg, ck = load(path)

    facts, fat_ok = [], 0
    for q, key in FACT_CASES:
        a = gen(m, cfg, tok, sid, q)
        ok = key in a
        fat_ok += ok
        facts.append((q, a, ok))

    ids_out, id_ok = [], 0
    for q in ID_CASES:
        a = gen(m, cfg, tok, sid, q)
        ok = ("梦喵" in a) and not re.search(r"(小鼓手|本鲸|缇宝|杂鱼)", a)
        id_ok += ok
        ids_out.append((q, a, ok))

    ood, ood_ok, echo = [], 0, 0
    for q in OOD:
        a = gen(m, cfg, tok, sid, q)
        ood_ok += shared(q, a)
        ood.append((q, a))

    allouts = [x[1] for x in facts] + [x[1] for x in ids_out] + [x[1] for x in ood]
    act = sum(1 for t in allouts if ACT.search(t))

    print(f"\n=== {name} ({path}) step={ck.get('step')} ===")
    print(f"常识 {fat_ok}/{len(FACT_CASES)}  |  身份 {id_ok}/{len(ID_CASES)}  |  "
          f"接地 {ood_ok}/{len(OOD)}  |  带动作 {act}/{len(allouts)}")
    print("常识错例:", [f"{q}→{a[:30]}" for q, a, ok in facts if not ok][:5])
    print("身份样例:", [(q, a[:34]) for q, a, ok in ids_out[:4]])
    print("接地样例:", [(q, a[:34]) for q, a in ood[:4]])
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return name, (fat_ok, id_ok, ood_ok, act, len(allouts))


def main():
    pairs = [(sys.argv[i], sys.argv[i + 1]) for i in range(1, len(sys.argv) - 1, 2)]
    if not pairs:
        pairs = [("sft20", "runs/sft20/best.pt"), ("sft23", "runs/sft23/best.pt")]
    for name, p in pairs:
        run(p, name)


if __name__ == "__main__":
    main()
