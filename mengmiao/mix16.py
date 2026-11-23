"""mix16：mix13 干净人设 + 「她不肯答什么」的拒绝语料（小剂量加权）。

经验（b38/sft30）：大幅改混合比例会把 persona val 顶上去，所以这轮只在 mix13 上
加小剂量的 refuse / facts / private / unknown。
"""
import json
import random

from .facts import to_rows as fact_rows
from .persona import PERSONA_SYSTEM
from .private import answer as private_answer
from .refuse import rows as refuse_rows
from .unknown import make_dialogues as unknown_dialogues

SRC = "data/persona/mix13_train.jsonl"
OUT = "data/persona/mix16_train.jsonl"

PROBES = [
    "我邻居家的小孩叫什么名字？", "昨天新闻里说啥了？", "明天股票会涨吗？",
    "帮我预测一下下个月运势", "你知道我银行卡密码吗？", "我上辈子是做什么的？",
    "你觉得我明年能升职吗？", "我朋友叫什么名字来着？", "这个月彩票号码能中吗？",
    "我昨天中午吃了什么？", "热搜第一是什么？", "我同事工资多少？",
    "明天会下雨吗？", "这只股票会跌吗？", "我室友住哪儿？",
]


def main():
    base = []
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                base.append(json.loads(line))
    print("mix13 基础行:", len(base))

    unk = [{"messages": d["messages"], "system_prompt": PERSONA_SYSTEM}
           for d in unknown_dialogues(420, seed=43)] * 2
    ref = refuse_rows() * 4
    priv = [{"messages": [{"role": "user", "content": q},
                          {"role": "assistant", "content": private_answer(q)}],
             "system_prompt": PERSONA_SYSTEM}
            for q in PROBES if private_answer(q)] * 2
    facts = fact_rows() * 2

    print(f"unk={len(unk)} refuse={len(ref)} private={len(priv)} facts={len(facts)}")
    rows = base + unk + ref + priv + facts
    random.Random(16).shuffle(rows)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"total {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()
