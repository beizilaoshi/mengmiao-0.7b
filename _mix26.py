"""mix26：mix22 + 把 195 组场景/建议/边界做成「接地式」训练对。

用户抱怨的不是「背答案」，而是表没命中时模型只会「呜哇！」。
所以这轮把表里那些「先接住这个词、再给一句人话」的写法教给模型，
用大量不同说法覆盖同一组，逼它学模式而不是背某一句。

    python -X utf8 -m _mix26
"""
import json
import random

from mengmiao.advice import ADVICE
from mengmiao.persona import PERSONA_SYSTEM
from mengmiao.situations import BOUNDARY, SITUATIONS

BASE = "data/persona/mix22_train.jsonl"
OUT = "data/persona/mix26_train.jsonl"

PRE = ["", "那个，", "欸，", "跟你说，", "今天", "我", "刚刚", "最近"]
TAIL = ["", "喵", "呀", "啊", "，有点烦", "，你说呢"]


def pairs():
    rng = random.Random(26)
    rows = []
    for words, answers in SITUATIONS:
        ans = answers[0]
        for w in list(words)[:3]:
            for pre in rng.sample(PRE, 3):
                q = (pre + w + rng.choice(TAIL)).strip()
                q = q.strip("，")
                if len(q) < 4:
                    continue
                rows.append({"messages": [{"role": "user", "content": q},
                                          {"role": "assistant", "content": ans}],
                             "system_prompt": PERSONA_SYSTEM})
    for words, ans in ADVICE:
        for w in list(words)[:3]:
            for pre in rng.sample(PRE, 3):
                q = (pre + w + rng.choice(TAIL)).strip().strip("，")
                if len(q) < 4:
                    continue
                rows.append({"messages": [{"role": "user", "content": q},
                                          {"role": "assistant", "content": ans}],
                             "system_prompt": PERSONA_SYSTEM})
    for words, answers in BOUNDARY:
        for w in list(words)[:2]:
            for ans in answers[:2]:
                rows.append({"messages": [{"role": "user", "content": w},
                                          {"role": "assistant", "content": ans}],
                             "system_prompt": PERSONA_SYSTEM})
    return rows


def main():
    base = [json.loads(l) for l in open(BASE, encoding="utf-8") if l.strip()]
    extra = pairs()
    seen, dedup = set(), []
    for r in extra:
        q = r["messages"][0]["content"]
        if q in seen:
            continue
        seen.add(q)
        dedup.append(r)
    rows = base + dedup * 3
    random.Random(26).shuffle(rows)
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"base {len(base)} + grounded {len(dedup)}x3 = {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()
