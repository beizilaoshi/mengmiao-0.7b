"""mix13：这一轮专治「胡言乱语」——短、干净、宁可少说。

- 从 mix12 里只保留「短且干净」的回答（≤50 字、无英文串、括号配平、无复读）
- 给「不会就承认」「接地」「身份」「常识」加权
- 去掉一部分括号动作，免得它只学会摆动作
"""
import json
import os
import random
import re

from .ground import to_rows as ground_rows
from .identity import to_rows as identity_rows
from .facts import to_rows as facts_rows
from .unknown import make_dialogues as unknown_dialogues
from .answers import EMO_PHRASES
from .situations import SITUATIONS, BOUNDARY

BASE = "data/persona"
RNG = random.Random(20261103)
ACTION = re.compile(r"[（(][^）)]{1,40}[）)]")


def clean(row):
    msg = row.get("messages") or []
    if len(msg) < 2:
        return None
    u = (msg[0].get("content") or "").strip()
    a = (msg[-1].get("content") or "").strip()
    if not u or not a:
        return None
    if len(a) > 50 or len(u) > 60:
        return None
    if len(a) < 2:
        return None
    if re.search(r"[A-Za-z]{3,}", a) or re.search(r"(.)\1{2,}", a):
        return None
    if a.count("（") != a.count("）") or a.count("(") != a.count(")"):
        return None
    if sum(1 for c in a if "\u4e00" <= c <= "\u9fff") < len(a) * 0.5:
        return None
    return {"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}],
            "system_prompt": row.get("system_prompt") or ""}


def strip_action(row):
    a = row["messages"][-1]["content"]
    a2 = ACTION.sub("", a).strip()
    if 2 <= len(a2) <= 50:
        row["messages"][-1]["content"] = a2
    return row


def table_rows():
    out = []
    for words, answers in SITUATIONS:
        for w in words[:1]:
            for a in answers:
                out.append({"messages": [{"role": "user", "content": w},
                                         {"role": "assistant", "content": a}]})
    for words, answers in BOUNDARY:
        for w in words[:1]:
            for a in answers:
                out.append({"messages": [{"role": "user", "content": w},
                                         {"role": "assistant", "content": a}]})
    for key, answers in EMO_PHRASES.items():
        for a in answers:
            out.append({"messages": [{"role": "user", "content": key},
                                     {"role": "assistant", "content": a}]})
    return out


def main():
    base_path = os.path.join(BASE, "mix12_train.jsonl")
    rows, dropped = [], 0
    for line in open(base_path, encoding="utf-8"):
        r = clean(json.loads(line))
        if r is None:
            dropped += 1
            continue
        if RNG.random() < 0.5:
            r = strip_action(r)
        rows.append(r)

    unk = unknown_dialogues(600, seed=31)
    ground = ground_rows(ground_dialogues_n(1500))
    ident = identity_rows()
    facts = facts_rows()
    table = table_rows()

    def rep(items, n):
        out = []
        for _ in range(n):
            out.extend(items)
        return out

    mix = rows + rep(unk, 6) + rep(table, 3) + rep(ground, 3) + rep(ident, 2) + rep(facts, 2)
    RNG.shuffle(mix)

    out_path = os.path.join(BASE, "mix13_train.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in mix:
            r.setdefault("system_prompt", "")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"base kept={len(rows)} dropped={dropped} | unk={len(unk)} table={len(table)} "
          f"ground={len(ground)} ident={len(ident)} facts={len(facts)}")
    print(f"total={len(mix)} -> {out_path}")


def ground_dialogues_n(n):
    from .ground import make_dialogues
    return make_dialogues(n, seed=77)


if __name__ == "__main__":
    main()
