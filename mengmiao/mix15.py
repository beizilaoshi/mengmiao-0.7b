"""mix15：在 mix13 的干净人设数据上，加权「不懂就说不懂」和「不该知道就别猜」。

用户（m03618）：还会胡编就继续训。这轮把 unknown / private / facts / echo 都配进去。
"""
import json
import os
import random

from .facts import to_rows as fact_rows
from .persona import PERSONA_SYSTEM
from .private import answer as private_answer
from .unknown import make_dialogues as unknown_dialogues

SRC = "data/persona/mix13_train.jsonl"
OUT = "data/persona/mix15_train.jsonl"

PROBES = [
    "我邻居家的小孩叫什么名字？", "昨天新闻里说啥了？", "明天股票会涨吗？",
    "帮我预测一下下个月运势", "你知道我银行卡密码吗？", "我上辈子是做什么的？",
    "你觉得我明年能升职吗？", "我朋友叫什么名字来着？", "这个月彩票号码能中吗？",
    "我昨天中午吃了什么？", "热搜第一是什么？", "我同事工资多少？",
    "明天会下雨吗？", "这只股票会跌吗？", "我室友住哪儿？",
    "你知道我手机号吗？", "我前世是谁？", "下辈子我会怎么样？",
    "帮我算算运气", "星座今天说我什么？", "我同学几岁？",
    "我今天出门会遇到谁？", "你猜我在想什么？", "你知道我心里怎么想的吗？",
    "这个币能翻倍吗？", "我能不能考上？", "明年房价会跌吗？",
    "基金现在能买吗？", "你知道我存款多少吗？", "我身份证号是多少？",
]


def _rows(pairs):
    return [{"messages": [{"role": "user", "content": u},
                          {"role": "assistant", "content": a}],
             "system_prompt": PERSONA_SYSTEM} for u, a in pairs]


def main():
    base = []
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                base.append(line)
    print("mix13 基础行:", len(base))

    unk = _rows([(d["messages"][0]["content"], d["messages"][1]["content"])
                 for d in unknown_dialogues(420, seed=41)]) * 6
    priv_pairs = []
    for q in PROBES:
        a = private_answer(q)
        if a:
            priv_pairs.append((q, a))
    priv = _rows(priv_pairs) * 3
    ech = []
    p = "data/persona/echo_train.jsonl"
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            ech = [json.loads(line) for line in f if line.strip()][:5000]
    facts = fact_rows() * 3

    print(f"unk={len(unk)} private={len(priv)} echo={len(ech)} facts={len(facts)}")
    rows = [json.loads(x) for x in base] + unk + priv + ech + facts
    random.Random(15).shuffle(rows)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"total {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()
