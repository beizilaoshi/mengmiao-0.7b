"""mix19：在 mix18 上加重「表里那些话」，让模型也学会这些说法。

    python -m _mix19        # 写出 data/persona/mix19_train.jsonl
"""
import json
import random

from mengmiao.advice import ADVICE
from mengmiao.answers import lookup
from mengmiao.persona import PERSONA_SYSTEM
from mengmiao.situations import BOUNDARY, SITUATIONS

SRC = "data/persona/mix18_train.jsonl"
OUT = "data/persona/mix19_train.jsonl"

META_PREFIX = ["", "那个，", "欸，", "请问", "你能", "能不能", "帮我", "跟我说说，", "简单讲讲，"]


def table_rows(per_group=3):
    """把 ADVICE / SITUATIONS / BOUNDARY 的问答各扩几份说法，做成训练行。"""
    rows = []
    rng = random.Random(19)
    for words, ans in ADVICE:
        for w in list(words)[:per_group]:
            for pre in rng.sample(META_PREFIX, 3):
                q = pre + w + rng.choice(["", "呀", "喵", "？", "啊?"])
                rows.append({"messages": [{"role": "user", "content": q},
                                          {"role": "assistant", "content": ans}],
                             "system_prompt": PERSONA_SYSTEM})
    for words, answers in SITUATIONS:
        w = words[0]
        for ans in answers[:2]:
            for pre in rng.sample(META_PREFIX, 2):
                q = pre + w + rng.choice(["了", "了喵", "了呀", "，有点烦"])
                rows.append({"messages": [{"role": "user", "content": q},
                                          {"role": "assistant", "content": ans}],
                             "system_prompt": PERSONA_SYSTEM})
    for words, answers in BOUNDARY:
        w = words[0]
        for ans in answers[:2]:
            q = rng.choice(["", "今天", "这会儿"]) + w
            rows.append({"messages": [{"role": "user", "content": q},
                                      {"role": "assistant", "content": ans}],
                             "system_prompt": PERSONA_SYSTEM})
    return rows


def main():
    base = []
    with open(SRC, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                base.append(json.loads(line))
    extra = table_rows()
    # 去重（问句完全一样只留一条）
    seen, dedup = set(), []
    for r in extra:
        q = r["messages"][0]["content"]
        if q in seen:
            continue
        seen.add(q)
        dedup.append(r)
    rows = base + dedup * 4
    random.Random(19).shuffle(rows)
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"base {len(base)} + table {len(dedup)}x4 = {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()
