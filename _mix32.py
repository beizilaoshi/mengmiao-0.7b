"""mix32：把「表/回响」数据跟大规模真人对话混在一起，做 48 小时的主训练集。

    python -X utf8 _mix32.py      # 写 data/persona/mix32_train.jsonl

来源：
  - data/persona/mix31_train.jsonl       （echo 接话 + 201 组表问答，保风味）
  - data/raw/stage6/chat/personalized_dialogue.jsonl（人设多轮，4 万段上限）
  - data/raw/stage6/chat/weibo.jsonl     （微博短对话，8 千段上限）
  - data/raw/lccc_large.jsonl.gz         （LCCC large，4 万段上限）
"""
import json
import random
import re

from mengmiao.stage6 import clean, jsonl_dialogs

OUT = "data/persona/mix32_train.jsonl"
BASE = "data/persona/mix31_train.jsonl"
PERSONALIZED = "data/raw/stage6/chat/personalized_dialogue.jsonl"
WEIBO = "data/raw/stage6/chat/weibo.jsonl"
LCCC = "data/raw/lccc_large.jsonl.gz"

BAD = re.compile(r"(https?://|www\.|[A-Za-z]{5,}|【|】|直播|代言|粉丝团|超话|转发|抽奖)")


def ok(u, a):
    if not (4 <= len(u) <= 60 and 4 <= len(a) <= 160):
        return False
    if BAD.search(u) or BAD.search(a):
        return False
    if u == a:
        return False
    return True


def pairs_from_turns(turns, limit):
    """把交替轮次切成 (user, assistant) 对。"""
    out = []
    for i in range(0, len(turns) - 1, 2):
        u, a = turns[i], turns[i + 1]
        if ok(u, a):
            out.append((u, a))
            if len(out) >= limit:
                break
    return out


def from_jsonl(path, dialogs_limit, per_limit):
    got, seen = [], 0
    try:
        for turns in jsonl_dialogs(path, min_turns=2, max_chars=1200):
            seen += 1
            got.extend(pairs_from_turns(turns, per_limit))
            if seen >= dialogs_limit:
                break
    except FileNotFoundError:
        print(f"missing {path}", flush=True)
    print(f"{path}: dialogs={seen} pairs={len(got)}", flush=True)
    return got


def from_lccc(path, dialogs_limit):
    from mengmiao.data import iter_dialogs
    got, seen = [], 0
    for turns in iter_dialogs([path]):
        seen += 1
        got.extend(pairs_from_turns([clean(t) for t in turns], 3))
        if seen >= dialogs_limit:
            break
    print(f"lccc: dialogs={seen} pairs={len(got)}", flush=True)
    return got


def main():
    base = [json.loads(l) for l in open(BASE, encoding="utf-8") if l.strip()]
    print(f"base rows={len(base)}", flush=True)

    raw = []
    raw += from_jsonl(PERSONALIZED, 40000, 3)
    raw += from_jsonl(WEIBO, 8000, 2)
    raw += from_lccc(LCCC, 40000)

    from mengmiao.persona import PERSONA_SYSTEM

    rows, seen_pairs = [], set()
    for u, a in raw:
        key = (u[:40], a[:40])
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        rows.append({"messages": [{"role": "user", "content": u},
                                  {"role": "assistant", "content": a}],
                     "system_prompt": PERSONA_SYSTEM})
    print(f"raw unique={len(rows)}", flush=True)

    allrows = base + rows
    random.Random(32).shuffle(allrows)
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in allrows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"total {len(allrows)} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
