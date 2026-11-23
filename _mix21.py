"""mix21：mix20 + 新拉进来的真人聊天（personalized_dialogue / weibo），让语感更像聊天。

    python -m _mix21
"""
import json
import random
import re

from mengmiao.persona import PERSONA_SYSTEM
from mengmiao.stage6 import jsonl_dialogs

SRC = "data/persona/mix20_train.jsonl"
OUT = "data/persona/mix21_train.jsonl"

CHAT = [
    ("data/raw/stage6/chat/personalized_dialogue.jsonl", 24000),
    ("data/raw/stage6/chat/weibo.jsonl", 8000),
]

_URL = re.compile(r"https?://|www\.")
_ASCII = re.compile(r"[A-Za-z]")


def good(turns):
    for t in turns:
        if _URL.search(t) or len(t) < 3 or len(t) > 160:
            return False
        if len(_ASCII.findall(t)) > max(3, len(t) * 0.15):
            return False
    return True


def to_messages(turns):
    msgs = []
    for i, t in enumerate(turns):
        role = "user" if i % 2 == 0 else "assistant"
        msgs.append({"role": role, "content": t})
    if msgs and msgs[-1]["role"] == "user":
        msgs = msgs[:-1]
    return msgs


def main():
    base = []
    with open(SRC, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                base.append(json.loads(line))
    print("base", len(base))

    extra = []
    for path, limit in CHAT:
        n = 0
        for turns in jsonl_dialogs(path, min_turns=2, max_chars=1000):
            if not good(turns):
                continue
            msgs = to_messages(turns)
            if len(msgs) < 2:
                continue
            extra.append({"messages": msgs, "system_prompt": PERSONA_SYSTEM})
            n += 1
            if n >= limit:
                break
        print(path, "->", n)

    rows = base + extra
    random.Random(21).shuffle(rows)
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("total", len(rows), "->", OUT)


if __name__ == "__main__":
    main()
