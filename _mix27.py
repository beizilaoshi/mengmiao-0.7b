"""mix27：「听见一句新话，接一句贴题又温柔的话」——专门练表没命中时的兜底。

组成：
  - echo_train.jsonl 5,000 条（任意日常话 -> 贴题回响）×2
  - mix26 里那批接地问答（SITUATIONS/ADVICE/BOUNDARY 拆出来的），挑 1,957×3 那部分
  - mix20 抽样 12,000 条保底流畅度
"""
import json
import random

OUT = "data/persona/mix27_train.jsonl"
rng = random.Random(27)


def load(p):
    rows = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    echo = load("data/persona/echo_train.jsonl") * 2
    mix26 = load("data/persona/mix26_train.jsonl")
    # mix26 前 68,314 行里，接地问答在 mix22 62,443 之后
    grounded = mix26[62443:]
    ground_extra = []
    for r in grounded:
        for _ in range(2):
            ground_extra.append(r)
    mix20 = rng.sample(load("data/persona/mix20_train.jsonl"), 12000)

    rows = echo + ground_extra + mix20
    rng.shuffle(rows)
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"echo {len(echo)} + grounded {len(ground_extra)} + mix20 {len(mix20)} = {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()
