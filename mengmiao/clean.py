# I love 梦喵
"""把训练表洗干净：去掉复读、括号不闭合、过长、无中文的样本，限制同一句回复出现次数。

原来的 SFT 表有 52% 是重复的——同一个问题同一个回答出现 80~90 次，
模型会「背下来」而不是「学会说话」，表现就是复读和生硬照搬。
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re

BAD = re.compile(r"(傻逼|操你|妈的|去死|公众号|加我微信|http)")
LOOP = re.compile(r"(.)\1{4,}")


def clean_reply(text: str) -> str | None:
    t = (text or "").strip()
    if not (2 <= len(t) <= 160):
        return None
    if not re.search(r"[\u4e00-\u9fa5]", t):
        return None
    if BAD.search(t) or LOOP.search(t):
        return None
    if t.count("（") != t.count("）") or t.count("(") != t.count(")"):
        return None
    if t.count("「") != t.count("」"):
        return None
    if t.count("喵") > 4:
        return None
    return t


def clean_user(text: str) -> str | None:
    t = (text or "").strip()
    if not (1 <= len(t) <= 120):
        return None
    if not re.search(r"[\u4e00-\u9fa5]", t):
        return None
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/persona/mix2_train.jsonl")
    ap.add_argument("--out", default="data/persona/mix3_train.jsonl")
    ap.add_argument("--max-per-reply", type=int, default=6)
    ap.add_argument("--max-per-pair", type=int, default=1)
    args = ap.parse_args()

    rows = []
    with open(args.src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    kept = []
    seen_pair = collections.Counter()
    seen_reply = collections.Counter()
    dropped = collections.Counter()
    for row in rows:
        msgs = row.get("messages") or []
        if len(msgs) < 2:
            dropped["short"] += 1
            continue
        u = clean_user(msgs[0].get("content"))
        a = clean_reply(msgs[1].get("content"))
        if not u or not a:
            dropped["bad"] += 1
            continue
        pair = (u, a)
        if seen_pair[pair] >= args.max_per_pair:
            dropped["dup_pair"] += 1
            continue
        if seen_reply[a] >= args.max_per_reply:
            dropped["dup_reply"] += 1
            continue
        seen_pair[pair] += 1
        seen_reply[a] += 1
        kept.append({"messages": [{"role": "user", "content": u},
                                  {"role": "assistant", "content": a}],
                     "system_prompt": row.get("system_prompt")})

    rng = random.Random(2028)
    rng.shuffle(kept)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"in {len(rows)} -> out {len(kept)}  dropped {dict(dropped)}")
    print(f"{args.out} ok")


if __name__ == "__main__":
    main()
