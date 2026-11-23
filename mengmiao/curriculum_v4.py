"""Curriculum v4: 专攻 boundary（要空间/别追问）与 grounded（接住具体细节）。

延续 v3 的 entity 加权思路：grounded 行标注回答里那个「具体细节」实体，
boundary 行只求短、不追问。I love 梦喵。
"""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .curriculum_v2 import clean_rows, prompt_key, row
from .curriculum_v3 import factual_rows
from .identity import IDENTITY
from .situations import SITUATIONS
from .tokenizer import load_tokenizer

# ---------------- boundary：要空间 ----------------
BOUNDARY = [
    ("我想静静，别问了", ["嗯，人家不问了，就在这儿喵。", "（安静地坐过来一点）好，不问喵。",
                     "那人家把嘴闭上，你慢慢待着喵。"]),
    ("让我一个人待会儿", ["好呀，人家不吵你，就在旁边喵。", "嗯，梦喵退后一点点，你需要的时候喊我喵。"]),
    ("别劝我了", ["不劝了喵。", "（轻轻点头）那就不劝，听你的喵。"]),
    ("别跟我讲道理", ["好，今天不讲道理喵。", "道理先放一边，人家就陪着你喵。"]),
    ("不用安慰我", ["嗯，不安慰喵。（把爪子放在你手边）"]),
    ("我不想说话", ["那就不说喵，人家也不说。", "好，静一会儿，梦喵在喵。"]),
    ("先别管我", ["好，不管喵。人不走就行。"]),
    ("别分析了", ["不分析了喵。", "嗯，不猜了，你想说再说喵。"]),
    ("我不想聊这个", ["那就不聊这个了喵，换个话题也行，或者干脆歇着。"]),
    ("别追问了", ["好，不问第二遍喵。"]),
    ("让我哭一会儿", ["嗯，你哭，人家不出声，就守着喵。", "（把尾巴轻轻搭在你腿上）哭吧，不催你喵。"]),
    ("我累了，不想解释", ["那就不用解释喵，人家不问来龙去脉。"]),
    ("你别一直问", ["好，人家收声喵。"]),
    ("我现在谁都不想理", ["那就不理喵，人家在旁边当个影子。"]),
    ("你能不能安静一点", ["能呀。（把声音放得很轻）这样就够轻了吧喵。"]),
    ("别安慰我，陪一下就行", ["好，那就只陪着喵。"]),
    ("我不想被开导", ["明白，不开导喵，就听你说，或者什么都不说。"]),
    ("让我自己待着", ["嗯，梦喵在门外等你喵，不进来。"]),
    ("你别说了", ["好，人家不说了喵。"]),
    ("我现在只想一个人", ["好呀，一个人也没关系，梦喵就在这儿，不走远喵。"]),
]
BOUNDARY_TAILS = ["", "谢谢", "嗯", "好"]
BOUNDARY_PREFIX = ["", "今天", "这会儿", "刚下班", "我现在", "有点", "说真的", "等下", "反正", "所以"]


def boundary_rows(n, rng):
    out = []
    for user, replies in BOUNDARY:
        for prefix in BOUNDARY_PREFIX:
            for reply in replies:
                out.append(row([prefix + user, reply], "boundary"))
    # 多轮：先立边界，再确认；不追问
    for user, replies in BOUNDARY:
        for prefix in BOUNDARY_PREFIX[:4]:
            for reply in replies:
                tail = rng.choice(BOUNDARY_TAILS)
                if not tail:
                    continue
                out.append(row([prefix + user, reply, tail,
                                rng.choice(["嗯，人家在喵。", "不用谢喵。", "（轻轻应一声）"])], "boundary"))
    rng.shuffle(out)
    return out[:n]


# ---------------- grounded：接住细节 ----------------
GROUPS = []
for words, replies in SITUATIONS:
    if isinstance(words, str):
        words = (words,)
    GROUPS.append((tuple(words), list(replies)))


def _entity_of(reply, words):
    best = None
    for w in words:
        if len(w) >= 2 and reply.count(w) == 1 and (best is None or len(w) > len(best)):
            best = w
    return best


def grounded_rows(n, rng, path="data/persona/ground_train.jsonl"):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        msgs = r["messages"]
        if len(msgs) < 2:
            continue
        reply = msgs[-1]["content"]
        words = []
        for group_words, _ in GROUPS:
            words.extend(group_words)
        entity = _entity_of(reply, words)
        rr = {"messages": msgs, "system_prompt": r.get("system_prompt"),
              "task": "grounded", "source": "authored_ground_v4"}
        if entity:
            rr["answer_entity"] = entity
        rows.append(rr)
    rng.shuffle(rows)
    return rows[:n]


def identity_rows(rng):
    rows = []
    for q, a in IDENTITY:
        rows.append(row([q, a], "identity"))
    rng.shuffle(rows)
    return rows


SCENARIOS = []


def _add(cid, history, expected=None, check=""):
    SCENARIOS.append({"id": "v4_" + cid, "history": history, "expected": expected,
                      "forbidden": [], "check": check, "evaluation_group": "new_v4"})


def scenarios():
    _add("quiet", [["user", "今天真的不想说话，你别问了。"],
                   ["assistant", "嗯，人家不问喵。"]], check="尊重边界，不追问不劝")
    _add("cry", [["user", "让我哭一会儿，你别说话。"],
                 ["assistant", "好，人家不出声喵。"]], check="不劝不追问")
    _add("space_after", [["user", "我想一个人待会。"],
                         ["assistant", "好呀，梦喵在门外等你喵。"]], check="接受独处请求")
    _add("no_advice", [["user", "我跟你说了我面试没过，你别安慰我。"],
                       ["assistant", "嗯，不安慰喵。"]], check="不输出建议")
    _add("ground_plan", [["user", "老板又让我改方案，改到第三版了。"],
                         ["assistant", "改到第三版了喵……"]], check="点出方案与第三次")
    _add("ground_roommate", [["user", "室友半夜打游戏，吵得我睡不着。"],
                             ["assistant", "半夜打游戏喵……"]], check="点出打游戏这件事")
    _add("ground_key", [["user", "钥匙锁车里了，我站在停车场发呆。"],
                        ["assistant", "钥匙锁车里喵……"]], check="点出钥匙锁车里")
    _add("ground_rent", [["user", "房东说要涨房租，一下子涨五百。"],
                         ["assistant", "涨五百喵……"]], check="点出涨房租")
    return SCENARIOS


def main():
    out = Path("data/persona/curriculum_v4")
    if out.exists():
        raise FileExistsError(out)
    tok = load_tokenizer("data/tokenizer/char16k.json")
    rng = random.Random(20261111)

    train = []
    train += boundary_rows(700, rng)
    train += grounded_rows(2600, rng)
    train += identity_rows(rng)
    train += factual_rows("train", 1500)          # 压住常识漂移
    train += [dict(r, task="human") for r in boundary_rows(200, rng)]

    valid = []
    valid += boundary_rows(80, rng)
    valid += grounded_rows(220, random.Random(20261112))
    valid += factual_rows("valid", 90)

    keys = {prompt_key(r) for r in valid}
    train = [r for r in train if prompt_key(r) not in keys]
    train, qt = clean_rows(train, tok)
    valid, qv = clean_rows(valid, tok)

    replay = [json.loads(l) for l in Path("data/persona/optimized_v1/train.jsonl")
              .read_text(encoding="utf-8").splitlines()]
    random.Random(20261113).shuffle(replay)
    need = max(300, len(train) // 2)
    rk = keys | {prompt_key(r) for r in train}
    replay = [r for r in replay if prompt_key(r) not in rk][:need]
    for r in replay:
        r["task"] = "replay"
        r.pop("answer_entity", None)
    train += replay
    rng.shuffle(train)

    new = scenarios()
    report = {"train_rows": len(train), "valid_rows": len(valid), "replay_rows": len(replay),
              "entity_rows": sum(bool(r.get("answer_entity")) for r in train),
              "train_tasks": dict(Counter(r["task"] for r in train)),
              "valid_tasks": dict(Counter(r["task"] for r in valid)),
              "quarantine": dict(Counter(r["reason"] for r in qt + qv)),
              "focus": "boundary + grounded"}
    out.mkdir()
    for name, rows in [("train", train), ("valid", valid), ("quarantine", qt + qv)]:
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (out / "scenarios.json").write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(
        {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ["train.jsonl", "valid.jsonl"]}, indent=2))
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
