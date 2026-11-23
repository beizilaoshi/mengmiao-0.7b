"""mix20：把 mix19 里「背下来」和「学错」的部分清掉。

    python -m _mix20

做三件事：
1. 同一问答对最多留 2 次（mix19 平均 3 次，重复最多的「你好。→拜拜。」198 次）；
2. 丢掉「打招呼却回再见」这类错位对（LCCC 切窗切坏的地方）；
3. 丢掉回答太短、纯标点、或含明显占位符的行。
"""
import collections
import json

SRC = "data/persona/mix19_train.jsonl"
OUT = "data/persona/mix20_train.jsonl"
CAP = 2

GREET = {"你好", "你好。", "你好！", "你好啊", "你好啊！", "在吗", "在吗？", "hi", "hello", "嗨", "哈喽"}
BYE = ("拜拜", "再见", "拜", "886", "晚安")


def bad_pair(q, a):
    q, a = q.strip(), a.strip()
    if q in GREET and a.startswith(BYE):
        return True
    if len(a) < 2 or not any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in a):
        return True
    if "{" in a or "}" in a or "USER" in a or "ASSISTANT" in a:
        return True
    return False


def main():
    seen = collections.Counter()
    kept, dropped_pair, dropped_cap = [], 0, 0
    with open(SRC, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            msgs = r.get("messages") or []
            if len(msgs) < 2:
                continue
            q, a = msgs[0]["content"], msgs[-1]["content"]
            if bad_pair(q, a):
                dropped_pair += 1
                continue
            key = (q.strip(), a.strip())
            if seen[key] >= CAP:
                dropped_cap += 1
                continue
            seen[key] += 1
            kept.append(r)
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)}  unique {len(seen)}  "
          f"dropped(bad pair) {dropped_pair}  dropped(cap) {dropped_cap} -> {OUT}")


if __name__ == "__main__":
    main()
