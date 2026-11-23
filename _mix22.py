"""mix22：只加「干净的人设多轮」，丢掉微博那种碎句子（把裸生成带坏了）。

    python -m _mix22
"""
import json
import random
import re

from mengmiao.persona import PERSONA_SYSTEM
from mengmiao.stage6 import jsonl_dialogs

SRC = "data/persona/mix20_train.jsonl"
OUT = "data/persona/mix22_train.jsonl"

DIALOG = "data/raw/stage6/chat/personalized_dialogue.jsonl"
LIMIT = 12000

_URL = re.compile(r"https?://|www\.|@|#")
_ASCII = re.compile(r"[A-Za-z]")


def good(turns):
    if len(turns) < 4:
        return False
    for t in turns:
        if _URL.search(t) or not (6 <= len(t) <= 120):
            return False
        if _ASCII.findall(t):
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
    base = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
    print("base", len(base))

    extra, n = [], 0
    for turns in jsonl_dialogs(DIALOG, min_turns=4, max_chars=700):
        if not good(turns):
            continue
        msgs = to_messages(turns)
        if len(msgs) < 4:
            continue
        extra.append({"messages": msgs, "system_prompt": PERSONA_SYSTEM})
        n += 1
        if n >= LIMIT:
            break
    print("dialogs", n)

    rows = base + extra
    random.Random(22).shuffle(rows)
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("total", len(rows), "->", OUT)


if __name__ == "__main__":
    main()
